#!/usr/bin/env python3
"""
Lecture Recording Processor (v2)
- Finds .m4a files under subject/recordings
- Transcribes via LemonFox AI (500MB limit)
- Generates lecture notes via OpenAI GPT-4
- Saves transcripts/notes, moves audio to processed, writes JSONL run log
- Robust retries, chunked note generation, idempotent, CLI flags
"""

import os
import sys
import time
import json
import math
import shutil
import argparse
import mimetypes
import textwrap
import subprocess
from pathlib import Path
from datetime import datetime, timezone
from typing import List, Dict, Optional, Tuple

import requests
from requests.adapters import HTTPAdapter, Retry
from openai import OpenAI
from tqdm import tqdm

try:
    from dotenv import load_dotenv  # optional
    load_dotenv()
except Exception:
    pass

# --------------------------
# Defaults
# --------------------------
DEFAULT_BASE = Path.home() / "Desktop" / "Lecture Recordings"
DEFAULT_SUBJECTS = ["AI", "VizML", "CV", "VIP"]
OPENAI_MODEL = "gpt-4o"  # Primary model
OPENAI_FALLBACK_MODEL = "gpt-4o-mini"  # Fallback when TPM limit reached

# --------------------------
# Helpers
# --------------------------
def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def sizeof_mb(p: Path) -> float:
    try:
        return p.stat().st_size / (1024 * 1024)
    except FileNotFoundError:
        return 0.0

def ensure_dirs(base: Path, subjects: List[str]) -> None:
    base.mkdir(parents=True, exist_ok=True)
    for s in subjects:
        sp = base / s
        (sp / "recordings").mkdir(parents=True, exist_ok=True)
        (sp / "transcripts").mkdir(exist_ok=True)
        (sp / "notes").mkdir(exist_ok=True)
        (sp / "processed").mkdir(exist_ok=True)

def build_session(timeout: int = 120) -> requests.Session:
    sess = requests.Session()
    retries = Retry(
        total=5,
        backoff_factor=0.8,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=frozenset(["GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS", "PATCH"])
    )
    adapter = HTTPAdapter(max_retries=retries, pool_connections=8, pool_maxsize=8)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    sess.request = _wrap_timeout(sess.request, timeout)  # type: ignore
    return sess

def _wrap_timeout(fn, timeout_default):
    def inner(method, url, **kwargs):
        if "timeout" not in kwargs:
            kwargs["timeout"] = timeout_default
        return fn(method, url, **kwargs)
    return inner

def mime_for(path: Path) -> str:
    # m4a can be audio/mp4 or audio/x-m4a depending on libs; most APIs accept audio/mp4
    mtype, _ = mimetypes.guess_type(path.name)
    return mtype or "audio/mp4"

def safe_stem(p: Path) -> str:
    # A friendlier stem (avoid mega-long names causing path issues)
    stem = p.stem.strip().replace(" ", "_")
    return stem[:120] if len(stem) > 120 else stem

def write_jsonl(log_path: Path, obj: Dict) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")

def idempotency_checks(subject_dir: Path, base_name: str) -> bool:
    t_dir = subject_dir / "transcripts"
    n_dir = subject_dir / "notes"
    # If any file already exists with the same base_name prefix, consider processed
    existing = list(t_dir.glob(f"{base_name}_transcript_*.*")) + list(n_dir.glob(f"{base_name}_notes_*.*"))
    return len(existing) > 0

def find_existing_transcript(subject_dir: Path, base_name: str) -> Optional[Path]:
    """Find existing transcript file for reuse to save API costs."""
    t_dir = subject_dir / "transcripts"
    existing_transcripts = list(t_dir.glob(f"{base_name}_transcript_*.*"))
    if existing_transcripts:
        # Return the most recent transcript
        return max(existing_transcripts, key=lambda p: p.stat().st_mtime)
    return None

def chunk_text(text: str, max_chars: int = 15000, overlap: int = 1000) -> List[str]:
    if len(text) <= max_chars:
        return [text]
    chunks = []
    i = 0
    while i < len(text):
        end = min(i + max_chars, len(text))
        chunks.append(text[i:end])
        if end == len(text):
            break
        i = end - overlap  # overlap for continuity
        if i < 0:
            i = 0
    return chunks

# --------------------------
# Core Processor
# --------------------------
class LectureProcessor:
    def __init__(self, base_path: Path, subjects: List[str], lemonfox_api_key: Optional[str], openai_api_key: Optional[str],
                 dry_run: bool = False, skip_existing: bool = True, only_subject: Optional[str] = None, max_files: Optional[int] = None):
        self.base_path = base_path
        self.subjects = subjects
        self.lemonfox_api_key = lemonfox_api_key
        self.openai_api_key = openai_api_key
        self.dry_run = dry_run
        self.skip_existing = skip_existing
        self.only_subject = only_subject
        self.max_files = max_files
        self.http = build_session(timeout=180)
        ensure_dirs(self.base_path, self.subjects)
        self.runlog = self.base_path / "_run_logs" / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"

    def verify_apis(self) -> bool:
        """Verify both API keys are valid and endpoints reachable."""
        errors: List[str] = []

        # LemonFox check
        if self.lemonfox_api_key:
            try:
                resp = self.http.get(
                    "https://api.lemonfox.ai/v1/models",
                    headers={"Authorization": f"Bearer {self.lemonfox_api_key}"},
                    timeout=10,
                )
                if resp.status_code == 401:
                    errors.append("LemonFox API key is invalid")
            except Exception as e:
                errors.append(f"LemonFox API unreachable: {e}")

        # OpenAI check
        if self.openai_api_key:
            try:
                client = OpenAI(api_key=self.openai_api_key)
                client.models.list()
            except Exception as e:
                errors.append(f"OpenAI API key invalid or API error: {e}")

        if errors:
            print("❌ API Verification Failed:")
            for err in errors:
                print(f"  - {err}")
            return False

        print("✅ API keys verified successfully")
        return True

    def check_api_keys(self) -> bool:
        missing = []
        if not self.lemonfox_api_key:
            missing.append("LEMONFOX_API_KEY")
        if not self.openai_api_key:
            missing.append("OPENAI_API_KEY")
        if missing:
            print(f"❌ Missing API keys: {', '.join(missing)}")
            print("Add to your .env or environment, e.g.:")
            for k in missing:
                print(f"  {k}=your_api_key_here")
            return False
        return True

    def find_audio_files(self) -> List[Path]:
        files: List[Path] = []
        subjects = [self.only_subject] if self.only_subject else self.subjects
        for subject in subjects:
            rec_path = self.base_path / subject / "recordings"
            if rec_path.exists():
                files.extend(sorted(rec_path.glob("*.m4a")))
        if self.max_files is not None:
            files = files[: self.max_files]
        return files

    # ---------------------- Transcription ----------------------
    def transcribe_audio(self, audio_file_path: Path) -> str:
        if not self.lemonfox_api_key:
            raise ValueError("LEMONFOX_API_KEY not set")
        if not audio_file_path.exists():
            raise FileNotFoundError(str(audio_file_path))

        # Auto-compress large files to avoid 413 Payload Too Large
        compressed_path: Optional[Path] = None
        try:
            audio_to_send, compressed_path = self._maybe_compress_audio(audio_file_path, threshold_mb=100.0)
        except Exception as e:
            print(f"⚠️  Compression step skipped due to error: {e}")
            audio_to_send = audio_file_path

        url = "https://api.lemonfox.ai/v1/audio/transcriptions"
        headers = {"Authorization": f"Bearer {self.lemonfox_api_key}"}
        data = {
            "language": "english",
            "response_format": "json",
            "speaker_labels": "true",
            "timestamp_granularities": "segment",
        }

        print(f"🔊 Transcribing: {audio_to_send.name} ({sizeof_mb(audio_to_send):.2f} MB)")
        if self.dry_run:
            return "[DRY-RUN] No transcript generated."

        # Progress indicator for transcription with retry logic
        try:
            with tqdm(total=100, desc="🎤 Transcribing", unit="%", bar_format="{l_bar}{bar}| {n:.0f}% [{elapsed}<{remaining}]") as pbar:
                max_retries = 3
                for attempt in range(max_retries):
                    try:
                        with audio_to_send.open("rb") as f:
                            files = {"file": (audio_to_send.name, f, mime_for(audio_to_send))}
                            resp = self.http.post(url, headers=headers, files=files, data=data)
                        
                        if resp.status_code != 200:
                            raise RuntimeError(f"LemonFox API error {resp.status_code}: {resp.text[:500]}")
                        
                        result = resp.json()
                        pbar.update(100)
                        return self.format_transcript(result)
                        
                    except Exception as e:
                        if attempt < max_retries - 1:
                            print(f"⚠️  Attempt {attempt + 1} failed: {e}")
                            print(f"🔄 Retrying in {2 ** attempt} seconds...")
                            time.sleep(2 ** attempt)  # Exponential backoff
                            pbar.n = 0  # Reset progress bar
                            pbar.refresh()
                        else:
                            raise RuntimeError(f"LemonFox API failed after {max_retries} attempts: {e}")
        finally:
            # Clean up temporary compressed file if we created one
            if compressed_path and compressed_path.exists():
                try:
                    compressed_path.unlink()
                except Exception:
                    pass

    def _maybe_compress_audio(self, audio_file_path: Path, threshold_mb: float = 100.0) -> Tuple[Path, Optional[Path]]:
        """If file exceeds threshold, create a compressed copy and return it.

        Returns (path_to_use, compressed_path_if_created). On failure or if not needed,
        returns the original path and None.
        """
        size_mb = sizeof_mb(audio_file_path)
        if size_mb <= threshold_mb:
            return audio_file_path, None

        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            print("⚠️  ffmpeg not found; cannot compress large file. Proceeding with original.")
            return audio_file_path, None

        out_path = audio_file_path.with_name(f"{safe_stem(audio_file_path)}_compressed{audio_file_path.suffix}")
        print(f"🗜️  Compressing large audio ({size_mb:.2f} MB) → {out_path.name}")
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(audio_file_path),
            "-c:a",
            "aac",
            "-b:a",
            "64k",
            "-ar",
            "22050",
            str(out_path),
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except subprocess.CalledProcessError as e:
            err = e.stderr.decode(errors="ignore") if e.stderr else str(e)
            raise RuntimeError(f"ffmpeg compression failed: {err[:400]}")

        new_size = sizeof_mb(out_path)
        print(f"🗜️  Compressed size: {new_size:.2f} MB (was {size_mb:.2f} MB)")
        return out_path, out_path

    def format_transcript(self, result: dict) -> str:
        out_lines: List[str] = []
        if "segments" in result:
            for seg in result["segments"]:
                spk = seg.get("speaker", "Unknown")
                txt = seg.get("text", "").strip()
                start = seg.get("start", 0.0)
                end = seg.get("end", 0.0)
                out_lines.append(f"[Speaker: {spk}] [{start:.2f}s - {end:.2f}s] {txt}")
        elif "speakers" in result:
            for blk in result["speakers"]:
                spk = blk.get("speaker", "Unknown")
                for seg in blk.get("segments", []):
                    txt = seg.get("text", "").strip()
                    start = seg.get("start", 0.0)
                    end = seg.get("end", 0.0)
                    out_lines.append(f"[Speaker: {spk}] [{start:.2f}s - {end:.2f}s] {txt}")
        else:
            txt = result.get("text") or result.get("transcript") or ""
            if not txt:
                # Fallback to stringify entire payload
                return json.dumps(result, ensure_ascii=False)
            # naive sentence chunk timestamps
            sentences = [s.strip() for s in txt.split(". ") if s.strip()]
            tps = 3.0
            for i, s in enumerate(sentences):
                out_lines.append(f"[{i*tps:.2f}s - {(i+1)*tps:.2f}s] {s}")
        return "\n".join(out_lines).strip()

    # ---------------------- Notes Generation ----------------------
    def _notes_prompt(self, subject: str, filename: str, transcript: str) -> str:
        """Single, comprehensive prompt for notes generation."""
        return textwrap.dedent(f"""
        You are an expert academic note-taker. Create comprehensive, well-structured lecture notes from this transcript.
        
        Subject: {subject}
        Lecture: {filename}
        
        Requirements:
        1. Create a single, continuous document (not parts or chunks)
        2. Use clear markdown formatting with proper hierarchy
        3. Include all key concepts, definitions, and examples from the lecture
        4. For mathematical content:
           - Use LaTeX notation: $...$ for inline, $$...$$ for display
           - Convert spoken math: "x squared" → $x^2$, "a over b" → $\\frac{{a}}{{b}}$
           - If formula is unclear, note: [Formula mentioned but unclear]
        5. Preserve technical accuracy while cleaning up speech artifacts
        6. Include a summary section at the end
        7. Note any action items or assignments mentioned
        
        Format as clean, professional lecture notes that a student could use for studying.
        
        Transcript:
        ---
        {transcript}
        ---
        
        Generate the complete lecture notes now:
        """).strip()

    def generate_lecture_notes(self, transcript: str, subject: str, filename: str) -> str:
        """Generate notes using OpenAI with single-pass generation and TPM fallback."""
        if not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY not set")
        if self.dry_run:
            return "# [DRY-RUN] Notes not generated\n"

        client = OpenAI(api_key=self.openai_api_key)
        transcript_length = len(transcript)
        
        print(f"📝 Generating notes in single pass ({transcript_length} chars)")
        prompt = self._notes_prompt(subject, filename, transcript)
        
        # Try primary model first
        try:
            response = client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=[
                    {"role": "system", "content": "You are an expert academic note-taker who creates clear, comprehensive lecture notes."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.7,
                max_tokens=4000,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            error_msg = str(e).lower()
            # Check if it's a TPM/rate limit error
            if any(keyword in error_msg for keyword in ["tpm", "rate limit", "quota", "limit exceeded", "too many requests"]):
                print(f"⚠️  TPM limit reached with {OPENAI_MODEL}, switching to {OPENAI_FALLBACK_MODEL}")
                try:
                    response = client.chat.completions.create(
                        model=OPENAI_FALLBACK_MODEL,
                        messages=[
                            {"role": "system", "content": "You are an expert academic note-taker who creates clear, comprehensive lecture notes."},
                            {"role": "user", "content": prompt},
                        ],
                        temperature=0.7,
                        max_tokens=4000,
                    )
                    print(f"✅ Successfully generated notes with {OPENAI_FALLBACK_MODEL}")
                    return response.choices[0].message.content.strip()
                except Exception as fallback_error:
                    raise RuntimeError(f"Both {OPENAI_MODEL} and {OPENAI_FALLBACK_MODEL} failed. Primary error: {e}, Fallback error: {fallback_error}")
            else:
                raise RuntimeError(f"OpenAI API error: {e}")


    # ---------------------- Persistence ----------------------
    def save_files(self, audio_file_path: Path, transcript: str, notes: str, subject: str) -> Tuple[Path, Path, Optional[Path]]:
        """Save transcript and notes files. Transcripts are preserved permanently to save API costs during testing."""
        base_name = safe_stem(audio_file_path)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        t_path = self.base_path / subject / "transcripts" / f"{base_name}_transcript_{timestamp}.txt"
        n_path = self.base_path / subject / "notes" / f"{base_name}_notes_{timestamp}.md"
        p_path = self.base_path / subject / "processed" / f"{base_name}_{timestamp}{audio_file_path.suffix}"

        if self.dry_run:
            print(f"💾 [DRY-RUN] Would save transcript → {t_path}")
            print(f"📝 [DRY-RUN] Would save notes     → {n_path}")
            print(f"📁 [DRY-RUN] Would move audio     → {p_path}")
            return t_path, n_path, None

        with t_path.open("w", encoding="utf-8") as f:
            f.write(transcript)
        with n_path.open("w", encoding="utf-8") as f:
            f.write(notes)

        # Move original audio to processed (idempotent; handle cross-device)
        shutil.move(str(audio_file_path), str(p_path))
        return t_path, n_path, p_path

    # ---------------------- Single File ----------------------
    def process_single_file(self, audio_file_path: Path) -> bool:
        subject = audio_file_path.parent.parent.name
        subj_dir = self.base_path / subject
        base_name = safe_stem(audio_file_path)

        print("\n" + "=" * 60)
        print(f"🎯 Processing: {audio_file_path.name}")
        print(f"📚 Subject:   {subject}")
        print("=" * 60)

        # Check for existing transcript to reuse (saves API costs)
        existing_transcript_path = find_existing_transcript(subj_dir, base_name)
        
        if self.skip_existing and idempotency_checks(subj_dir, base_name):
            print("🔁 Skipping: appears already processed (matching transcript/notes found).")
            return True

        run_rec = {
            "ts": now_iso(),
            "subject": subject,
            "audio": str(audio_file_path),
            "size_mb": round(sizeof_mb(audio_file_path), 3),
            "status": "started",
        }
        write_jsonl(self.runlog, run_rec)

        t0 = time.time()
        try:
            t1 = time.time()
            
            # Reuse existing transcript if available to save API costs
            if existing_transcript_path and existing_transcript_path.exists():
                print(f"♻️  Reusing existing transcript: {existing_transcript_path.name}")
                with existing_transcript_path.open("r", encoding="utf-8") as f:
                    transcript = f.read()
                print(f"📖 Loaded transcript ({len(transcript)} chars) - API call saved!")
            else:
                transcript = self.transcribe_audio(audio_file_path)
            
            t2 = time.time()
            notes = self.generate_lecture_notes(transcript, subject, audio_file_path.name)
            t3 = time.time()
            t_path, n_path, p_path = self.save_files(audio_file_path, transcript, notes, subject)

            # Previews
            if transcript:
                prev = (transcript[:200] + "…") if len(transcript) > 200 else transcript
                print(f"\n📖 Transcript preview:\n{prev}")
            if notes:
                prev = (notes[:200] + "…") if len(notes) > 200 else notes
                print(f"\n📋 Notes preview:\n{prev}")

            dt = time.time() - t0
            print(f"\n✅ Done in {dt:.1f}s  (transcribe {t2-t1:.1f}s | notes {t3-t2:.1f}s)")
            run_rec.update({
                "status": "ok",
                "transcript_path": str(t_path),
                "notes_path": str(n_path),
                "processed_audio": str(p_path) if p_path else None,
                "timings": {"total_s": round(dt, 2), "transcribe_s": round(t2-t1, 2), "notes_s": round(t3-t2, 2)}
            })
            write_jsonl(self.runlog, run_rec)
            return True

        except Exception as e:
            print(f"❌ Error: {e}")
            run_rec.update({"status": "error", "error": str(e)})
            write_jsonl(self.runlog, run_rec)
            return False

    # ---------------------- Batch ----------------------
    def process_all(self) -> Dict[str, int]:
        # Verify APIs before proceeding
        if not self.verify_apis():
            return {"total": 0, "success": 0, "error": 1}
        # Basic presence check as well
        if not self.check_api_keys():
            return {"total": 0, "success": 0, "error": 1}
        files = self.find_audio_files()
        if not files:
            print("📭 No .m4a files found. Place audio in:")
            subs = [self.only_subject] if self.only_subject else self.subjects
            for s in subs:
                print(f"  - {self.base_path / s / 'recordings'}")
            return {"total": 0, "success": 0, "error": 0}

        print(f"🎯 Found {len(files)} file(s) to process")
        stats = {"total": len(files), "success": 0, "error": 0}
        
        # Overall progress bar for batch processing
        with tqdm(total=len(files), desc="📁 Processing files", unit="file", bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} files [{elapsed}<{remaining}]") as pbar:
            for i, f in enumerate(files, 1):
                print(f"\n📁 File {i}/{len(files)}: {f.name}")
                ok = self.process_single_file(f)
                if ok:
                    stats["success"] += 1
                else:
                    stats["error"] += 1
                pbar.update(1)
                
                if i < len(files) and not self.dry_run:
                    time.sleep(1.5)  # gentle pacing
        return stats

# --------------------------
# CLI
# --------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="Lecture Recording Processor")
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE, help="Base folder containing subject directories")
    ap.add_argument("--subjects", type=str, default=",".join(DEFAULT_SUBJECTS), help="Comma-separated subjects to initialize/scan")
    ap.add_argument("--only-subject", type=str, default=None, help="Process only this subject (e.g., AI)")
    ap.add_argument("--single", type=Path, default=None, help="Process a single .m4a file (overrides scanning)")
    ap.add_argument("--dry-run", action="store_true", help="Do not call APIs or move files; just simulate")
    ap.add_argument("--skip-existing", action="store_true", default=True, help="Skip if outputs already exist (default)")
    ap.add_argument("--no-skip-existing", action="store_true", help="Disable idempotency skip")
    ap.add_argument("--max-files", type=int, default=None, help="Process at most N files")
    return ap.parse_args()

def main():
    args = parse_args()
    subjects = [s.strip() for s in args.subjects.split(",") if s.strip()]
    skip_existing = False if args.no_skip_existing else args.skip_existing

    print("🎓 Lecture Recording Processor (v2)")
    print("=" * 50)
    print("1) 🔍 Find .m4a files in subject/recordings")
    print("2) 🎤 Transcribe via LemonFox AI (500MB limit)")
    print("3) 📝 Generate notes via OpenAI GPT-4")
    print("4) 📁 Save transcript/notes; move audio to processed")
    print("=" * 50)
    print(f"Base:      {args.base}")
    print(f"Subjects:  {subjects}")
    if args.only_subject:
        print(f"Only subj: {args.only_subject}")
    if args.single:
        print(f"Single:    {args.single}")
    if args.dry_run:
        print("Mode:      DRY-RUN (no API calls / moves)")
    print("=" * 50)

    lp = LectureProcessor(
        base_path=args.base,
        subjects=subjects,
        lemonfox_api_key=os.getenv("LEMONFOX_API_KEY"),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        dry_run=args.dry_run,
        skip_existing=skip_existing,
        only_subject=args.only_subject,
        max_files=args.max_files,
    )

    if args.single:
        ok = lp.process_single_file(args.single)
        stats = {"total": 1, "success": 1 if ok else 0, "error": 0 if ok else 1}
    else:
        stats = lp.process_all()

    # Summary
    print("\n" + "=" * 50)
    print("📊 SUMMARY")
    print("=" * 50)
    print(f"Total:    {stats['total']}")
    print(f"✅ Success:{stats['success']}")
    print(f"❌ Error:  {stats['error']}")
    if stats.get("total", 0) > 0:
        print(f"\n🧾 Run log: {lp.runlog}")

if __name__ == "__main__":
    main()
