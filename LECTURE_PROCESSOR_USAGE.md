# Lecture Processor Usage Guide

## Quick Start

1. **Setup API Keys**: Edit `.env` file with your API keys:
   ```
   LEMONFOX_API_KEY=your_lemonfox_api_key_here
   OPENAI_API_KEY=your_openai_api_key_here
   ```

2. **Place Audio Files**: Put `.m4a` files in:
   ```
   ~/Desktop/Lecture Recordings/
   ├── AI/recordings/
   ├── VizML/recordings/
   ├── CV/recordings/
   └── VIP/recordings/
   ```

3. **Run Processor**:
   ```bash
   source venv/bin/activate
   python lecture_processor.py
   ```

## What It Does

1. 🔍 Finds all `.m4a` files in subject folders
2. 🎤 Transcribes using LemonFox AI (with speaker labels & timestamps)
3. 📝 Generates lecture notes using ChatGPT
4. 📁 Organizes outputs in structured folders
5. ♻️ **Reuses existing transcripts** to save API costs during testing

## Output Structure

For each lecture, you get:
- **Transcript**: `{filename}_transcript_{timestamp}.txt`
- **Notes**: `{filename}_notes_{timestamp}.md`
- **Processed Audio**: Moved to `processed/` folder

## Folder Organization

```
Lecture Recordings/
├── AI/
│   ├── recordings/     # ← Put .m4a files here
│   ├── transcripts/    # ← Generated transcripts
│   ├── notes/         # ← Generated notes
│   └── processed/     # ← Moved audio files
├── VizML/ (same structure)
├── CV/ (same structure)
└── VIP/ (same structure)
```

## Example Usage

1. Place `lecture1.m4a` in `~/Desktop/Lecture Recordings/AI/recordings/`
2. Run `python lecture_processor.py`
3. Get:
   - `AI/transcripts/lecture1_transcript_20241201_143022.txt`
   - `AI/notes/lecture1_notes_20241201_143022.md`
   - `AI/processed/lecture1_20241201_143022.m4a`

## Cost-Saving Features

- **Transcript Preservation**: Transcripts are never deleted and are reused when available
- **Idempotent Processing**: Skips files that have already been processed
- **API Cost Savings**: Reuses existing transcripts instead of re-transcribing

## Troubleshooting

- **Missing API Keys**: Add them to `.env` file
- **No Files Found**: Check that `.m4a` files are in `recordings/` folders
- **API Errors**: Check your API key validity and credits
