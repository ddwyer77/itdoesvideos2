"""
FFmpeg rendering for lyrics videos.
Uses Pillow for frame-by-frame text rendering (no libass dependency).
Supports white background, transparent overlay (ProRes 4444), and burning onto background video.
ALL outputs include audio.
"""
import re
import subprocess
from pathlib import Path
from typing import List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

from .ffmpeg_mux import find_ffmpeg, get_duration


# ---------------------------------------------------------------------------
# ASS parsing helpers
# ---------------------------------------------------------------------------

class _KaraokeWord:
    __slots__ = ("text", "duration_cs")
    def __init__(self, text, duration_cs):
        self.text = text
        self.duration_cs = duration_cs


class _DialogueEvent:
    __slots__ = ("start", "end", "lines", "font_size", "pos_x", "pos_y", "scale_x", "blur")
    def __init__(self):
        self.start = 0.0
        self.end = 0.0
        self.lines = []
        self.font_size = 60
        self.pos_x = None
        self.pos_y = None
        self.scale_x = 100
        self.blur = 0.0


def _parse_ass_time(t):
    parts = t.strip().split(":")
    h, m = int(parts[0]), int(parts[1])
    sc = parts[2].split(".")
    s, cs = int(sc[0]), int(sc[1])
    return h * 3600 + m * 60 + s + cs / 100.0


_OVERRIDE_RE = re.compile(r"\{([^}]*)\}")
_K_TAG_RE = re.compile(r"\\k(\d+)")
_FS_RE = re.compile(r"\\fs(\d+)")
_POS_RE = re.compile(r"\\pos\((\d+),(\d+)\)")
_FSCX_RE = re.compile(r"\\fscx(\d+)")
_BLUR_RE = re.compile(r"\\blur([\d.]+)")
_BLOCK_RE = re.compile(r"\{([^}]*)\}([^{]*)")


def _parse_ass_dialogue(ass_path):
    events = []
    style_info = {"font_name": "Arial Narrow", "base_font_size": 60, "scale_x": 90, "alignment": 5,
                  "play_res_x": 1080, "play_res_y": 1920}

    with open(ass_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    # Parse PlayRes from [Script Info]
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("PlayResX:"):
            try:
                style_info["play_res_x"] = int(stripped.split(":", 1)[1].strip())
            except ValueError:
                pass
        elif stripped.startswith("PlayResY:"):
            try:
                style_info["play_res_y"] = int(stripped.split(":", 1)[1].strip())
            except ValueError:
                pass

    for line in lines:
        if line.startswith("Style:"):
            parts = line.split(",")
            if len(parts) >= 23:
                style_info["font_name"] = parts[1].strip()
                style_info["base_font_size"] = int(parts[2].strip())
                if len(parts) > 12:
                    style_info["scale_x"] = int(parts[12].strip())
                if len(parts) > 18:
                    style_info["alignment"] = int(parts[18].strip())

    for line in lines:
        if not line.startswith("Dialogue:"):
            continue
        parts = line.split(",", 9)
        if len(parts) < 10:
            continue

        ev = _DialogueEvent()
        ev.start = _parse_ass_time(parts[1])
        ev.end = _parse_ass_time(parts[2])
        text_field = parts[9].strip()

        override_match = _OVERRIDE_RE.match(text_field)
        if override_match:
            ov = override_match.group(1)
            m = _FS_RE.search(ov)
            if m:
                ev.font_size = int(m.group(1))
            m = _POS_RE.search(ov)
            if m:
                ev.pos_x, ev.pos_y = int(m.group(1)), int(m.group(2))
            m = _FSCX_RE.search(ov)
            if m:
                ev.scale_x = int(m.group(1))
            m = _BLUR_RE.search(ov)
            if m:
                ev.blur = float(m.group(1))
        else:
            ev.font_size = style_info["base_font_size"]
            ev.scale_x = style_info["scale_x"]

        for tl in text_field.split("\\N"):
            wl = []
            matches = list(_BLOCK_RE.finditer(tl))
            if matches:
                for m in matches:
                    ov_content = m.group(1)
                    txt = m.group(2).strip()
                    km = _K_TAG_RE.search(ov_content)
                    dur = int(km.group(1)) if km else 0
                    if txt:
                        for wt in txt.split():
                            if wt:
                                wl.append(_KaraokeWord(wt, dur))
                                dur = 0
            else:
                for wt in tl.strip().split():
                    if wt:
                        wl.append(_KaraokeWord(wt, 0))
            if wl:
                ev.lines.append(wl)
        if ev.lines:
            events.append(ev)

    return events, style_info


# ---------------------------------------------------------------------------
# Pillow frame renderer
# ---------------------------------------------------------------------------

def _get_font(font_name, size, scale_x=100):
    effective_size = int(size * scale_x / 100)
    candidates = [
        f"/System/Library/Fonts/{font_name}.ttf",
        f"/System/Library/Fonts/Supplemental/{font_name}.ttf",
        f"/Library/Fonts/{font_name}.ttf",
        "/System/Library/Fonts/Supplemental/Arial Narrow.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
    ]
    for p in candidates:
        try:
            return ImageFont.truetype(p, effective_size)
        except (OSError, IOError):
            pass
    try:
        return ImageFont.truetype("Arial", effective_size)
    except (OSError, IOError):
        return ImageFont.load_default()


def _find_active_event(events, t):
    """Find which dialogue event should be displayed at time t.

    Rules:
      1. If t falls within an event's [start, end) window, use that event.
      2. If t is PAST an event's end but BEFORE the next event's start,
         keep showing the previous event (linger effect).
      3. If t is before the very first event, show nothing.
    """
    # Events are assumed sorted by start time (ASS files are sequential)
    best = None
    for i, ev in enumerate(events):
        if ev.start <= t < ev.end:
            # Currently within this phrase's active window
            return ev
        if ev.start <= t:
            # We're past this event's start; check if we should linger
            # Linger until the next event begins
            next_start = events[i + 1].start if i + 1 < len(events) else float('inf')
            if t < next_start:
                return ev
    return None


def _render_frame_white(draw, events, t, width, height, font_name, style_info,
                        font_color=(255, 255, 255), stroke_color=(0, 0, 0), stroke_width=4):
    # Find the active event: prefer the one whose start <= t < end,
    # but let a phrase LINGER until the next phrase begins.
    active_ev = _find_active_event(events, t)
    if active_ev is None:
        return

    ev = active_ev

    # Scale font size from ASS PlayRes coordinate space to actual render dimensions
    play_res_x = style_info.get("play_res_x", 1080)
    play_res_y = style_info.get("play_res_y", 1920)
    scale_factor = min(width / play_res_x, height / play_res_y)
    scaled_font_size = max(12, int(ev.font_size * scale_factor))
    scaled_stroke = max(1, int(stroke_width * scale_factor)) if stroke_width > 0 else 0

    font = _get_font(font_name, scaled_font_size, ev.scale_x)
    elapsed_cs = (t - ev.start) * 100
    line_texts = [" ".join(w.text for w in lw) for lw in ev.lines]
    lh_list, lw_list = [], []
    for lt in line_texts:
        bb = draw.textbbox((0, 0), lt, font=font,
                           stroke_width=scaled_stroke)
        lw_list.append(bb[2] - bb[0])
        lh_list.append(bb[3] - bb[1])
    spacing = int(max(lh_list) * 0.25) if lh_list else 10
    total_h = sum(lh_list) + spacing * (len(lh_list) - 1) if lh_list else 0

    # Always center text in the frame (ignore \pos from ASS)
    bx = width // 2
    by = (height - total_h) // 2

    cum = 0.0
    yo = by
    for li, lwords in enumerate(ev.lines):
        if li >= len(line_texts):
            break
        lw, lh = lw_list[li], lh_list[li]
        xc = bx - lw // 2
        for word in lwords:
            wb = draw.textbbox((0, 0), word.text, font=font,
                               stroke_width=scaled_stroke)
            ww = wb[2] - wb[0]
            # Reveal word at the START of its timing window, not the end
            if cum <= elapsed_cs:
                draw.text((xc, yo), word.text, fill=font_color, font=font,
                          stroke_width=scaled_stroke,
                          stroke_fill=stroke_color if scaled_stroke > 0 else None)
            cum += word.duration_cs
            sb = draw.textbbox((0, 0), " ", font=font,
                               stroke_width=scaled_stroke)
            xc += ww + (sb[2] - sb[0])
        yo += lh + spacing


def _render_frame_alpha(img, draw, events, t, width, height, font_name, style_info,
                        font_color=(255, 255, 255), stroke_color=(0, 0, 0), stroke_width=4):
    active_ev = _find_active_event(events, t)
    if active_ev is None:
        return

    ev = active_ev

    # Scale font size from ASS PlayRes coordinate space to actual render dimensions
    play_res_x = style_info.get("play_res_x", 1080)
    play_res_y = style_info.get("play_res_y", 1920)
    scale_factor = min(width / play_res_x, height / play_res_y)
    scaled_font_size = max(12, int(ev.font_size * scale_factor))
    scaled_stroke = max(1, int(stroke_width * scale_factor)) if stroke_width > 0 else 0

    font = _get_font(font_name, scaled_font_size, ev.scale_x)
    elapsed_cs = (t - ev.start) * 100
    line_texts = [" ".join(w.text for w in lw) for lw in ev.lines]
    lh_list, lw_list = [], []
    for lt in line_texts:
        bb = draw.textbbox((0, 0), lt, font=font,
                           stroke_width=scaled_stroke)
        lw_list.append(bb[2] - bb[0])
        lh_list.append(bb[3] - bb[1])
    spacing = int(max(lh_list) * 0.25) if lh_list else 10
    total_h = sum(lh_list) + spacing * (len(lh_list) - 1) if lh_list else 0

    # Always center text in the frame (ignore \pos from ASS)
    bx = width // 2
    by = (height - total_h) // 2

    # Font color with full alpha for RGBA mode
    fill_rgba = (font_color[0], font_color[1], font_color[2], 255)
    stroke_rgba = (stroke_color[0], stroke_color[1], stroke_color[2], 255) if scaled_stroke > 0 else None

    cum = 0.0
    yo = by
    for li, lwords in enumerate(ev.lines):
        if li >= len(line_texts):
            break
        lw, lh = lw_list[li], lh_list[li]
        xc = bx - lw // 2
        for word in lwords:
            wb = draw.textbbox((0, 0), word.text, font=font,
                               stroke_width=scaled_stroke)
            ww = wb[2] - wb[0]
            # Reveal word at the START of its timing window, not the end
            if cum <= elapsed_cs:
                draw.text((xc, yo), word.text, fill=fill_rgba, font=font,
                          stroke_width=scaled_stroke,
                          stroke_fill=stroke_rgba)
            cum += word.duration_cs
            sb = draw.textbbox((0, 0), " ", font=font,
                               stroke_width=scaled_stroke)
            xc += ww + (sb[2] - sb[0])
        yo += lh + spacing


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def render_lyrics_video(ass_file, audio_file, output_path, width, height, fps=30,
                        render_type="white", background_video=None, ffmpeg_path=None,
                        font_color=(255, 255, 255), stroke_color=(0, 0, 0), stroke_width=4):
    if not ffmpeg_path:
        ffmpeg_path = find_ffmpeg()
    if not ffmpeg_path:
        return False, "FFmpeg not found. Install with: brew install ffmpeg"
    text_style = {"font_color": font_color, "stroke_color": stroke_color, "stroke_width": stroke_width}
    try:
        if render_type == "white":
            return _render_white_background(ass_file, audio_file, output_path, width, height, fps, ffmpeg_path, text_style)
        elif render_type == "transparent":
            return _render_transparent_overlay(ass_file, audio_file, output_path, width, height, fps, ffmpeg_path, text_style)
        elif render_type == "burn":
            if not background_video or not background_video.exists():
                return False, "Background video required for burn mode"
            return _render_burn_on_background(ass_file, audio_file, background_video, output_path, width, height, fps, ffmpeg_path, text_style)
        elif render_type == "dual":
            return render_dual_outputs(ass_file, audio_file, output_path, width, height, fps, ffmpeg_path, text_style)
        else:
            return False, f"Unknown render type: {render_type}"
    except Exception as e:
        return False, f"Render error: {str(e)}"


def render_dual_outputs(ass_file, audio_file, renders_dir, width, height, fps=30, ffmpeg_path=None, text_style=None):
    if text_style is None:
        text_style = {"font_color": (255, 255, 255), "stroke_color": (0, 0, 0), "stroke_width": 4}
    if not ffmpeg_path:
        ffmpeg_path = find_ffmpeg()
    if not ffmpeg_path:
        return False, "FFmpeg not found. Install with: brew install ffmpeg"
    try:
        renders_dir.mkdir(parents=True, exist_ok=True)
        sd = ass_file.parent
        awp = sd / "lyrics_white.ass"
        aap = sd / "lyrics_alpha.ass"
        if not awp.exists():
            awp = ass_file
        if not aap.exists():
            aap = ass_file
        wp = renders_dir / f"white_{width}x{height}.mp4"
        ap = renders_dir / f"alpha_{width}x{height}.mov"

        print("[Dual Render] Starting white MP4 render...")
        ws, we = _render_white_background(awp, audio_file, wp, width, height, fps, ffmpeg_path, text_style)
        if not ws:
            return False, f"White MP4 render failed: {we}"
        print(f"[Dual Render] White MP4 complete: {wp.name}")

        print("[Dual Render] Starting alpha MOV render...")
        als, ale = _render_transparent_overlay(aap, audio_file, ap, width, height, fps, ffmpeg_path, text_style)
        if not als:
            print(f"[Dual Render] Alpha MOV failed: {ale}")
            return True, f"Partial success: White MP4 rendered, but alpha MOV failed: {ale}"
        print(f"[Dual Render] Alpha MOV complete: {ap.name}")
        return True, None
    except Exception as e:
        return False, f"Dual render error: {str(e)}"


# ---------------------------------------------------------------------------
# Internal renderers
# ---------------------------------------------------------------------------

def _pipe_frames_to_ffmpeg(proc, events, style_info, width, height, fps, total_frames, mode="rgb", text_style=None):
    """Generate frames via Pillow and write to FFmpeg stdin. Returns (success, error)."""
    if text_style is None:
        text_style = {"font_color": (255, 255, 255), "stroke_color": (0, 0, 0), "stroke_width": 4}
    font_name = style_info.get("font_name", "Arial Narrow")
    font_color = text_style.get("font_color", (255, 255, 255))
    stroke_color = text_style.get("stroke_color", (0, 0, 0))
    stroke_width = text_style.get("stroke_width", 4)
    is_alpha = (mode == "rgba")

    for frame_num in range(total_frames):
        t = frame_num / fps
        if is_alpha:
            img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            draw = ImageDraw.Draw(img)
            _render_frame_alpha(img, draw, events, t, width, height, font_name, style_info,
                                font_color=font_color, stroke_color=stroke_color, stroke_width=stroke_width)
        else:
            img = Image.new("RGB", (width, height), (255, 255, 255))
            draw = ImageDraw.Draw(img)
            _render_frame_white(draw, events, t, width, height, font_name, style_info,
                                font_color=font_color, stroke_color=stroke_color, stroke_width=stroke_width)

        try:
            proc.stdin.write(img.tobytes())
        except BrokenPipeError:
            break

        if frame_num % (fps * 2) == 0:
            pct = int(frame_num / total_frames * 100)
            print(f"[Pillow Render]   {pct}% ({frame_num}/{total_frames} frames)")

    # Close stdin and wait for FFmpeg
    try:
        proc.stdin.close()
    except Exception:
        pass
    # Set stdin to None so communicate() doesn't try to flush it (Python 3.9 compat)
    proc.stdin = None

    stdout, stderr = proc.communicate(timeout=300)
    if proc.returncode != 0:
        return False, f"FFmpeg encode error: {stderr.decode('utf-8', errors='replace')}"
    return True, None


def _render_white_background(ass_file, audio_file, output_path, width, height, fps, ffmpeg_path, text_style=None):
    """Render with white background to H.264 MP4 (includes audio)."""
    try:
        audio_duration = get_duration(audio_file)
        if not audio_duration:
            return False, "Could not determine audio duration"
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        events, style_info = _parse_ass_dialogue(ass_file)
        if not events:
            return False, "No dialogue events found in ASS file"
        
        total_frames = int(audio_duration * fps)
        print(f"[Pillow Render] White BG: {width}x{height} @ {fps}fps, {total_frames} frames, {len(events)} events")
        
        cmd = [
            str(ffmpeg_path), '-y',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24',
            '-s', f'{width}x{height}', '-r', str(fps),
            '-i', 'pipe:0',
            '-i', str(audio_file),
            '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
            '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-b:a', '192k',
            '-shortest', '-movflags', '+faststart',
            str(output_path)
        ]
        
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        ok, err = _pipe_frames_to_ffmpeg(proc, events, style_info, width, height, fps, total_frames, "rgb", text_style)
        if ok:
            print("[Pillow Render] White MP4 complete")
        return ok, err
        
    except subprocess.TimeoutExpired:
        return False, "Render timed out"
    except Exception as e:
        return False, f"Unexpected error: {str(e)}"


def _render_transparent_overlay(ass_file, audio_file, output_path, width, height, fps, ffmpeg_path, text_style=None):
    """Render transparent overlay to ProRes 4444 MOV with alpha."""
    try:
        audio_duration = get_duration(audio_file)
        if not audio_duration:
            return False, "Could not determine audio duration"
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        events, style_info = _parse_ass_dialogue(ass_file)
        if not events:
            return False, "No dialogue events found in ASS file"

        total_frames = int(audio_duration * fps)
        print(f"[Pillow Render] Alpha overlay: {width}x{height} @ {fps}fps, {total_frames} frames")

        cmd = [
            str(ffmpeg_path), '-y',
            '-f', 'rawvideo', '-pix_fmt', 'rgba',
            '-s', f'{width}x{height}', '-r', str(fps),
            '-i', 'pipe:0',
            '-i', str(audio_file),
            '-c:v', 'prores_ks', '-profile:v', '4',
            '-pix_fmt', 'yuva444p10le',
            '-c:a', 'pcm_s16le',
            '-shortest',
            str(output_path)
        ]

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        ok, err = _pipe_frames_to_ffmpeg(proc, events, style_info, width, height, fps, total_frames, "rgba", text_style)
        if ok:
            has_alpha = verify_alpha_channel(output_path, ffmpeg_path)
            print(f"[Pillow Render] Alpha overlay complete (alpha={'yes' if has_alpha else 'no'})")
        return ok, err
        
    except subprocess.TimeoutExpired:
        return False, "Render timed out"
    except Exception as e:
        return False, f"Unexpected error: {str(e)}"


def verify_alpha_channel(video_path, ffmpeg_path):
    try:
        ffprobe_path = ffmpeg_path.parent / "ffprobe"
        if not ffprobe_path.exists():
            ffprobe_path = "ffprobe"
        cmd = [str(ffprobe_path), '-v', 'error', '-select_streams', 'v:0',
               '-show_entries', 'stream=pix_fmt', '-of', 'default=noprint_wrappers=1:nokey=1',
               str(video_path)]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            pf = result.stdout.strip()
            return 'yuva' in pf or 'rgba' in pf
        return False
    except Exception:
        return True


def _render_burn_on_background(ass_file, audio_file, background_video, output_path, width, height, fps, ffmpeg_path, text_style=None):
    """Burn lyrics onto background video, replace audio."""
    if text_style is None:
        text_style = {"font_color": (255, 255, 255), "stroke_color": (0, 0, 0), "stroke_width": 4}
    try:
        audio_duration = get_duration(audio_file)
        video_duration = get_duration(background_video)
        if not audio_duration or not video_duration:
            return False, "Could not determine media durations"
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        events, style_info = _parse_ass_dialogue(ass_file)
        if not events:
            return False, "No dialogue events found in ASS file"

        font_name = style_info.get("font_name", "Arial Narrow")
        font_color = text_style.get("font_color", (255, 255, 255))
        stroke_color = text_style.get("stroke_color", (0, 0, 0))
        stroke_width = text_style.get("stroke_width", 4)
        total_frames = int(audio_duration * fps)
        print(f"[Pillow Render] Burn on BG: {width}x{height} @ {fps}fps, {total_frames} frames")

        decode_cmd = [
            str(ffmpeg_path), '-stream_loop', '-1',
            '-i', str(background_video),
            '-vf', f'scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2',
            '-pix_fmt', 'rgb24', '-f', 'rawvideo',
            '-t', str(audio_duration), '-r', str(fps), 'pipe:1'
        ]
        encode_cmd = [
            str(ffmpeg_path), '-y',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24',
            '-s', f'{width}x{height}', '-r', str(fps),
            '-i', 'pipe:0',
            '-i', str(audio_file),
            '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
            '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-b:a', '192k',
            '-shortest', '-movflags', '+faststart',
            str(output_path)
        ]
        
        decoder = subprocess.Popen(decode_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        encoder = subprocess.Popen(encode_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        frame_size = width * height * 3

        for frame_num in range(total_frames):
            t = frame_num / fps
            raw_frame = decoder.stdout.read(frame_size)
            if len(raw_frame) < frame_size:
                raw_frame = b'\x00' * frame_size
            img = Image.frombytes("RGB", (width, height), raw_frame)
            draw = ImageDraw.Draw(img)
            _render_frame_white(draw, events, t, width, height, font_name, style_info,
                                font_color=font_color, stroke_color=stroke_color, stroke_width=stroke_width)
            try:
                encoder.stdin.write(img.tobytes())
            except BrokenPipeError:
                break
            if frame_num % (fps * 2) == 0:
                pct = int(frame_num / total_frames * 100)
                print(f"[Pillow Render]   {pct}% ({frame_num}/{total_frames})")

        try:
            encoder.stdin.close()
        except Exception:
            pass
        encoder.stdin = None  # Python 3.9 compat
        try:
            decoder.stdout.close()
        except Exception:
            pass

        _, enc_stderr = encoder.communicate(timeout=120)
        decoder.wait(timeout=10)

        if encoder.returncode != 0:
            return False, f"FFmpeg encode error: {enc_stderr.decode('utf-8', errors='replace')}"

        print("[Pillow Render] Burn on background complete")
        return True, None
        
    except subprocess.TimeoutExpired:
        return False, "Render timed out"
    except Exception as e:
        return False, f"Unexpected error: {str(e)}"
