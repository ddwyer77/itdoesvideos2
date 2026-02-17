"""Controller for single-item video generation workflow."""

import time
from pathlib import Path
from typing import Optional, Dict, Any
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Slot
from dataclasses import dataclass, field
from PIL import Image, ImageFilter

from .replicate_client import ReplicateClient
from .ffmpeg_mux import (
    mux_audio_to_video, find_ffmpeg, extract_last_frame,
    concatenate_videos, get_media_duration, overlay_alpha_video
)


def expand_image_locally(image_path: Path, output_path: Path, target_aspect: str = "9:16") -> Path:
    """
    Expand an image to the target aspect ratio using PIL.
    Places the original image centered on a blurred/scaled background.
    
    Args:
        image_path: Source image path
        output_path: Destination path for expanded image
        target_aspect: Target aspect ratio string (e.g. "9:16")
        
    Returns:
        Path to the expanded image
    """
    # Parse aspect ratio
    parts = target_aspect.split(":")
    aspect_w, aspect_h = int(parts[0]), int(parts[1])
    
    img = Image.open(image_path)
    img = img.convert("RGB")
    orig_w, orig_h = img.size
    
    # Calculate target dimensions that contain the original image
    # and match the aspect ratio
    orig_aspect = orig_w / orig_h
    target_ratio = aspect_w / aspect_h
    
    if orig_aspect > target_ratio:
        # Image is wider than target - expand height
        new_w = orig_w
        new_h = int(orig_w / target_ratio)
    else:
        # Image is taller than target - expand width
        new_h = orig_h
        new_w = int(orig_h * target_ratio)
    
    # Create background: scale the original to fill, then blur heavily
    bg = img.resize((new_w, new_h), Image.LANCZOS)
    bg = bg.filter(ImageFilter.GaussianBlur(radius=40))
    
    # Darken the background slightly
    from PIL import ImageEnhance
    enhancer = ImageEnhance.Brightness(bg)
    bg = enhancer.enhance(0.6)
    
    # Paste original centered on the blurred background
    paste_x = (new_w - orig_w) // 2
    paste_y = (new_h - orig_h) // 2
    bg.paste(img, (paste_x, paste_y))
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bg.save(output_path, "PNG", quality=95)
    
    return output_path


@dataclass
class SingleSessionState:
    """Holds state for a single video generation session."""
    image_path: Optional[Path] = None
    audio_path: Optional[Path] = None
    expanded_image_path: Optional[Path] = None
    raw_video_path: Optional[Path] = None
    final_video_path: Optional[Path] = None
    
    expand_prediction_id: Optional[str] = None
    video_prediction_id: Optional[str] = None
    expand_time: Optional[float] = None
    video_time: Optional[float] = None
    
    # Overlay state
    overlay_alpha_path: Optional[Path] = None
    overlay_audio_path: Optional[Path] = None


class SingleWorkerSignals(QObject):
    """Signals for single workers."""
    stage_started = Signal(str)  # stage name
    stage_completed = Signal(str, dict)  # stage name, outputs dict
    stage_failed = Signal(str, str)  # stage name, error message
    log = Signal(str)  # log message
    progress_update = Signal(str, str)  # stage, message


class ExpandSingleWorker(QRunnable):
    """Worker for expanding a single image."""
    
    def __init__(self, image_path: Path, output_dir: Path, client: ReplicateClient):
        super().__init__()
        self.image_path = image_path
        self.output_dir = output_dir
        self.client = client
        self.signals = SingleWorkerSignals()
    
    @Slot()
    def run(self):
        try:
            self.signals.stage_started.emit("expand")
            self.signals.log.emit("Starting image expansion...")
            
            expanded_path = self.output_dir / f"{self.image_path.stem}__expanded.png"
            used_api = False
            
            # Try google/nano-banana API first
            try:
                self.signals.log.emit("[Expand] Running google/nano-banana for 9:16 expansion...")
                with open(self.image_path, "rb") as f:
                    output = self.client.client.run(
                        "google/nano-banana",
                        input={
                            "prompt": "Make me this exact image, but expand it to 9x16",
                            "image_input": [f],
                            "aspect_ratio": "9:16",
                        }
                    )
                
                self.signals.log.emit("[Expand] API returned output, downloading...")
                
                # Try output.read() first, then URL download
                downloaded = False
                if hasattr(output, 'read'):
                    try:
                        expanded_path.parent.mkdir(parents=True, exist_ok=True)
                        with open(expanded_path, 'wb') as f:
                            f.write(output.read())
                        downloaded = True
                    except Exception:
                        pass
                
                if not downloaded:
                    output_url = None
                    if hasattr(output, 'url'):
                        output_url = str(output.url)
                    elif isinstance(output, str):
                        output_url = output
                    elif isinstance(output, list) and len(output) > 0:
                        item = output[0]
                        output_url = str(item.url) if hasattr(item, 'url') else str(item)
                    
                    if output_url:
                        dl_ok, dl_err = self.client.download_file(output_url, expanded_path)
                        if not dl_ok:
                            raise Exception(f"Download failed: {dl_err}")
                        downloaded = True
                
                if downloaded and expanded_path.exists():
                    used_api = True
                    self.signals.log.emit("[Expand] API expansion successful!")
                else:
                    raise Exception("No output downloaded")
                    
            except Exception as api_err:
                self.signals.log.emit(f"[Expand] API failed: {api_err}")
                self.signals.log.emit("[Expand] Falling back to local expansion (blurred background)...")
                
                try:
                    expand_image_locally(self.image_path, expanded_path, "9:16")
                    self.signals.log.emit("[Expand] Local expansion complete")
                except Exception as local_err:
                    self.signals.stage_failed.emit("expand", 
                        f"Both API and local expansion failed.\nAPI: {api_err}\nLocal: {local_err}")
                    return
            
            method = "API (google/nano-banana)" if used_api else "local (blurred bg)"
            self.signals.log.emit(f"Expand complete ({method}): {expanded_path.name}")
            self.signals.stage_completed.emit("expand", {
                'expanded_path': expanded_path,
                'prediction_id': None,
                'expand_time': None
            })
            
        except Exception as e:
            self.signals.stage_failed.emit("expand", str(e))


class VideoSingleWorker(QRunnable):
    """Worker for generating a single video."""
    
    def __init__(self, image_path: Path, prompt: str, output_dir: Path, 
                 client: ReplicateClient, duration: int = 10):
        super().__init__()
        self.image_path = image_path
        self.prompt = prompt
        self.output_dir = output_dir
        self.client = client
        self.duration = duration
        self.signals = SingleWorkerSignals()
    
    @Slot()
    def run(self):
        try:
            self.signals.stage_started.emit("video")
            self.signals.log.emit(f"Starting video generation ({self.duration}s)...")
            
            # Validate image exists
            if not self.image_path.exists():
                self.signals.stage_failed.emit("video", f"Image not found: {self.image_path}")
                return
            
            # Step 1: Create prediction
            self.signals.log.emit("[Video] Uploading image and creating prediction...")
            try:
                with open(self.image_path, "rb") as f:
                    prediction = self.client.client.predictions.create(
                        model="minimax/hailuo-2.3-fast",
                        input={
                            "first_frame_image": f,
                            "prompt": self.prompt,
                            "duration": self.duration,
                            "resolution": "768p",
                            "prompt_optimizer": True,
                        }
                    )
                self.signals.log.emit(f"[Video] Prediction created: {prediction.id} (status: {prediction.status})")
            except Exception as e:
                self.signals.stage_failed.emit("video", f"Failed to create prediction: {str(e)}")
                return
            
            # Step 2: Poll until complete
            start_time = time.time()
            last_status = prediction.status
            poll_count = 0
            timeout = 600  # 10 min
            
            while prediction.status not in ("succeeded", "failed", "canceled"):
                elapsed = time.time() - start_time
                if elapsed > timeout:
                    self.signals.stage_failed.emit("video", f"Prediction timed out after {timeout}s")
                    return
                
                time.sleep(3)
                prediction.reload()
                poll_count += 1
                
                if prediction.status != last_status:
                    self.signals.log.emit(f"[Video] Status: {prediction.status} ({elapsed:.0f}s)")
                    last_status = prediction.status
                elif poll_count % 5 == 0:  # Every ~15 seconds
                    self.signals.log.emit(f"[Video] Waiting... status={prediction.status} ({elapsed:.0f}s)")
            
            elapsed = time.time() - start_time
            self.signals.log.emit(f"[Video] Prediction finished: {prediction.status} ({elapsed:.1f}s)")
            
            if prediction.status != "succeeded":
                error_msg = f"Prediction {prediction.status}"
                if prediction.error:
                    error_msg += f": {prediction.error}"
                self.signals.stage_failed.emit("video", error_msg)
                return
            
            # Step 3: Get output URL
            output_url = prediction.output
            if isinstance(output_url, list) and len(output_url) > 0:
                output_url = output_url[0]
            if hasattr(output_url, 'url'):
                output_url = str(output_url.url)
            
            self.signals.log.emit("[Video] Downloading generated video...")
            
            # Step 4: Download video
            video_path = self.output_dir / f"{self.image_path.stem}__video.mp4"
            download_success, download_error = self.client.download_file(str(output_url), video_path)
            
            if not download_success:
                self.signals.stage_failed.emit("video", download_error)
                return
            
            self.signals.log.emit(f"Video generation complete: {video_path.name}")
            self.signals.stage_completed.emit("video", {
                'video_path': video_path,
                'prediction_id': prediction.id,
                'video_time': prediction.metrics.get('predict_time') if prediction.metrics else None
            })
            
        except Exception as e:
            self.signals.stage_failed.emit("video", str(e))


class MuxSingleWorker(QRunnable):
    """Worker for muxing audio to a single video."""
    
    def __init__(self, video_path: Path, audio_path: Path, output_path: Path,
                 loop_audio: bool, trim_video: bool, loop_video_for_long_audio: bool,
                 long_audio_mode: str, prompt: str, client: ReplicateClient,
                 raw_videos_dir: Path):
        super().__init__()
        self.video_path = video_path
        self.audio_path = audio_path
        self.output_path = output_path
        self.loop_audio = loop_audio
        self.trim_video = trim_video
        self.loop_video_for_long_audio = loop_video_for_long_audio
        self.long_audio_mode = long_audio_mode
        self.prompt = prompt
        self.client = client
        self.raw_videos_dir = raw_videos_dir
        self.signals = SingleWorkerSignals()
    
    @Slot()
    def run(self):
        try:
            self.signals.stage_started.emit("mux")
            self.signals.log.emit("Starting audio muxing...")
            
            # Handle long audio with double generation if needed
            video_to_mux = self.video_path
            
            if self.loop_video_for_long_audio and self.long_audio_mode == "double_generation":
                audio_duration = get_media_duration(self.audio_path)
                video_duration = get_media_duration(self.video_path)
                
                if audio_duration and video_duration and audio_duration > video_duration + 1:
                    self.signals.log.emit(f"Audio ({audio_duration:.1f}s) > video ({video_duration:.1f}s), generating second video")
                    
                    remaining_duration = audio_duration - video_duration
                    second_video_duration = 6 if remaining_duration <= 6 else 10
                    
                    self.signals.progress_update.emit("mux", "Extracting last frame...")
                    
                    # Extract last frame
                    last_frame_path = self.raw_videos_dir / f"{self.video_path.stem}__lastframe.png"
                    success, error_msg = extract_last_frame(
                        self.video_path,
                        last_frame_path,
                        find_ffmpeg()
                    )
                    
                    if not success:
                        self.signals.stage_failed.emit("mux", f"Failed to extract last frame: {error_msg}")
                        return
                    
                    self.signals.progress_update.emit("mux", f"Generating second video ({second_video_duration}s)...")
                    
                    # Generate second video
                    try:
                        success, second_video_url, _, _ = self.client.generate_video(
                            last_frame_path,
                            self.prompt,
                            duration=second_video_duration
                        )
                        
                        if not success:
                            self.signals.stage_failed.emit("mux", "Second video generation failed")
                            return
                        
                        # Download second video
                        second_video_path = self.raw_videos_dir / f"{self.video_path.stem}__second.mp4"
                        self.client.download_file(second_video_url, second_video_path)
                        
                    except Exception as e:
                        self.signals.stage_failed.emit("mux", f"Second video generation failed: {str(e)}")
                        return
                    
                    # Concatenate videos
                    self.signals.progress_update.emit("mux", "Concatenating videos...")
                    
                    concatenated_path = self.raw_videos_dir / f"{self.video_path.stem}__concatenated.mp4"
                    success, error_msg = concatenate_videos(
                        [self.video_path, second_video_path],
                        concatenated_path,
                        find_ffmpeg()
                    )
                    
                    if not success:
                        self.signals.stage_failed.emit("mux", f"Failed to concatenate: {error_msg}")
                        return
                    
                    video_to_mux = concatenated_path
                    self.signals.log.emit("Videos concatenated successfully")
            
            # Mux audio
            self.signals.progress_update.emit("mux", "Muxing audio...")
            
            success, error_msg = mux_audio_to_video(
                video_to_mux,
                self.audio_path,
                self.output_path,
                loop_audio=self.loop_audio,
                trim_video=self.trim_video,
                loop_video_for_long_audio=self.loop_video_for_long_audio and self.long_audio_mode == "duplicate_reverse",
                ffmpeg_path=find_ffmpeg()
            )
            
            if not success:
                self.signals.stage_failed.emit("mux", error_msg)
                return
            
            self.signals.log.emit(f"Mux complete: {self.output_path.name}")
            self.signals.stage_completed.emit("mux", {
                'final_path': self.output_path
            })
            
        except Exception as e:
            self.signals.stage_failed.emit("mux", str(e))


class OverlaySingleWorker(QRunnable):
    """Worker for compositing a lyric overlay on top of a video."""
    
    def __init__(self, base_video: Path, alpha_overlay: Path, output_path: Path):
        super().__init__()
        self.base_video = base_video
        self.alpha_overlay = alpha_overlay
        self.output_path = output_path
        self.signals = SingleWorkerSignals()
    
    @Slot()
    def run(self):
        try:
            self.signals.stage_started.emit("overlay")
            self.signals.log.emit("Compositing lyric overlay on video...")
            
            if not self.base_video.exists():
                self.signals.stage_failed.emit("overlay", f"Base video not found: {self.base_video}")
                return
            
            if not self.alpha_overlay.exists():
                self.signals.stage_failed.emit("overlay", f"Alpha overlay not found: {self.alpha_overlay}")
                return
            
            success, error_msg = overlay_alpha_video(
                self.base_video,
                self.alpha_overlay,
                self.output_path,
                find_ffmpeg()
            )
            
            if not success:
                self.signals.stage_failed.emit("overlay", error_msg)
                return
            
            self.signals.log.emit(f"Overlay composite complete: {self.output_path.name}")
            self.signals.stage_completed.emit("overlay", {
                'final_path': self.output_path
            })
            
        except Exception as e:
            self.signals.stage_failed.emit("overlay", str(e))


class SingleController(QObject):
    """Controller for single video generation workflow."""
    
    # Signals
    stage_started = Signal(str)
    stage_completed = Signal(str, dict)
    stage_failed = Signal(str, str)
    log = Signal(str)
    progress_update = Signal(str, str)
    
    def __init__(self, client: ReplicateClient, output_dir: Path):
        super().__init__()
        self.client = client
        self.output_dir = output_dir
        self.threadpool = QThreadPool()
        self.session = SingleSessionState()
        
        # Create output subdirectories
        self.expanded_dir = output_dir / "expanded"
        self.raw_dir = output_dir / "raw"
        self.final_dir = output_dir / "final"
        self.logs_dir = output_dir / "logs"
        
        for dir_path in [self.expanded_dir, self.raw_dir, self.final_dir, self.logs_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
    
    def set_image(self, image_path: Path):
        """Set the source image."""
        self.session.image_path = image_path
    
    def set_audio(self, audio_path: Optional[Path]):
        """Set the audio file."""
        self.session.audio_path = audio_path
    
    def set_overlay(self, alpha_path: Optional[Path], audio_path: Optional[Path]):
        """Set the lyric overlay (alpha MOV + audio from overlay)."""
        self.session.overlay_alpha_path = alpha_path
        self.session.overlay_audio_path = audio_path
        # When overlay is set, also set the audio
        if audio_path:
            self.session.audio_path = audio_path
    
    def run_expand(self):
        """Run expand stage."""
        if not self.session.image_path:
            self.stage_failed.emit("expand", "No image selected")
            return
        
        worker = ExpandSingleWorker(
            self.session.image_path,
            self.expanded_dir,
            self.client
        )
        worker.signals.stage_started.connect(self.stage_started)
        worker.signals.stage_completed.connect(self._on_expand_completed)
        worker.signals.stage_failed.connect(self.stage_failed)
        worker.signals.log.connect(self.log)
        
        self.threadpool.start(worker)
    
    def run_video(self, prompt: str, duration: int = 10):
        """Run video generation stage."""
        if not self.session.expanded_image_path:
            self.stage_failed.emit("video", "No expanded image available. Run Expand first.")
            return
        
        worker = VideoSingleWorker(
            self.session.expanded_image_path,
            prompt,
            self.raw_dir,
            self.client,
            duration
        )
        worker.signals.stage_started.connect(self.stage_started)
        worker.signals.stage_completed.connect(self._on_video_completed)
        worker.signals.stage_failed.connect(self.stage_failed)
        worker.signals.log.connect(self.log)
        
        self.threadpool.start(worker)
    
    def run_mux(self, loop_audio: bool, trim_video: bool, loop_video_for_long_audio: bool,
                long_audio_mode: str, prompt: str):
        """Run mux stage."""
        if not self.session.raw_video_path:
            self.stage_failed.emit("mux", "No video available. Run Generate Video first.")
            return
        
        if not self.session.audio_path:
            self.stage_failed.emit("mux", "No audio selected")
            return
        
        final_path = self.final_dir / f"{self.session.image_path.stem}__final.mp4"
        
        worker = MuxSingleWorker(
            self.session.raw_video_path,
            self.session.audio_path,
            final_path,
            loop_audio,
            trim_video,
            loop_video_for_long_audio,
            long_audio_mode,
            prompt,
            self.client,
            self.raw_dir
        )
        worker.signals.stage_started.connect(self.stage_started)
        worker.signals.stage_completed.connect(self._on_mux_completed)
        worker.signals.stage_failed.connect(self.stage_failed)
        worker.signals.log.connect(self.log)
        worker.signals.progress_update.connect(self.progress_update)
        
        self.threadpool.start(worker)
    
    def run_overlay(self):
        """Run overlay compositing stage (after mux)."""
        if not self.session.final_video_path:
            self.stage_failed.emit("overlay", "No muxed video available. Run Mux first.")
            return
        
        if not self.session.overlay_alpha_path:
            self.stage_failed.emit("overlay", "No overlay alpha file set.")
            return
        
        # Output goes next to the muxed video, with _lyrics suffix
        base_name = self.session.final_video_path.stem
        overlay_output = self.final_dir / f"{base_name}_lyrics.mp4"
        
        worker = OverlaySingleWorker(
            self.session.final_video_path,
            self.session.overlay_alpha_path,
            overlay_output
        )
        worker.signals.stage_started.connect(self.stage_started)
        worker.signals.stage_completed.connect(self._on_overlay_completed)
        worker.signals.stage_failed.connect(self.stage_failed)
        worker.signals.log.connect(self.log)
        
        self.threadpool.start(worker)
    
    def run_all(self, prompt: str, loop_audio: bool, trim_video: bool,
                loop_video_for_long_audio: bool, long_audio_mode: str):
        """Run all stages sequentially."""
        # This will be implemented using signal chaining
        # Start with expand, and connect signals to trigger next stages
        pass
    
    def reset_session(self):
        """Reset the session state."""
        self.session = SingleSessionState()
        self.session.image_path = None
        self.session.audio_path = None
        self.log.emit("Session reset")
    
    @Slot(str, dict)
    def _on_expand_completed(self, stage: str, outputs: dict):
        """Handle expand completion."""
        self.session.expanded_image_path = outputs['expanded_path']
        self.session.expand_prediction_id = outputs.get('prediction_id')
        self.session.expand_time = outputs.get('expand_time')
        self.stage_completed.emit(stage, outputs)
    
    @Slot(str, dict)
    def _on_video_completed(self, stage: str, outputs: dict):
        """Handle video generation completion."""
        self.session.raw_video_path = outputs['video_path']
        self.session.video_prediction_id = outputs.get('prediction_id')
        self.session.video_time = outputs.get('video_time')
        self.stage_completed.emit(stage, outputs)
    
    @Slot(str, dict)
    def _on_mux_completed(self, stage: str, outputs: dict):
        """Handle mux completion."""
        self.session.final_video_path = outputs['final_path']
        self.stage_completed.emit(stage, outputs)
    
    @Slot(str, dict)
    def _on_overlay_completed(self, stage: str, outputs: dict):
        """Handle overlay compositing completion."""
        # Update final path to the overlaid version
        self.session.final_video_path = outputs['final_path']
        self.stage_completed.emit(stage, outputs)



