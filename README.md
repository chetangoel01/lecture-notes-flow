# Lecture Recording Processor

An automated Python tool that transcribes lecture recordings and generates comprehensive lecture notes using AI.

## Features

- 🎤 **Audio Transcription**: Transcribes `.m4a` audio files using LemonFox AI with speaker labels and timestamps
- 📝 **Note Generation**: Automatically generates well-structured lecture notes using OpenAI GPT-4
- 📁 **Organized Output**: Automatically organizes transcripts, notes, and processed audio files
- ♻️ **Cost-Efficient**: Reuses existing transcripts to save API costs during testing
- 🔄 **Idempotent**: Skips already-processed files to avoid duplicate work
- 🗜️ **Auto-Compression**: Automatically compresses large audio files (>100MB) before transcription
- ⚡ **Robust**: Built-in retry logic and error handling for API calls

## Requirements

- Python 3.8+
- `ffmpeg` (optional, for audio compression of large files)
- API keys for:
  - [LemonFox AI](https://lemonfox.ai) (for transcription)
  - [OpenAI](https://platform.openai.com) (for note generation)

## Installation

1. Clone this repository:
   ```bash
   git clone <repository-url>
   cd lecture-notes-flow
   ```

2. Create a virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Set up your API keys by creating a `.env` file in the project root:
   ```bash
   LEMONFOX_API_KEY=your_lemonfox_api_key_here
   OPENAI_API_KEY=your_openai_api_key_here
   ```

   **Important**: Never commit your `.env` file to version control. It's already included in `.gitignore`.

## Usage

### Basic Usage

1. **Organize your audio files**: Place `.m4a` files in the following structure:
   ```
   ~/Desktop/Lecture Recordings/
   ├── AI/recordings/
   │   └── lecture1.m4a
   ├── VizML/recordings/
   ├── CV/recordings/
   └── VIP/recordings/
   ```

2. **Run the processor**:
   ```bash
   python lecture_processor.py
   ```

   The script will:
   - Find all `.m4a` files in subject folders
   - Transcribe each file using LemonFox AI
   - Generate lecture notes using OpenAI GPT-4
   - Save outputs and move processed audio files

### Advanced Options

```bash
# Process only a specific subject
python lecture_processor.py --only-subject AI

# Process a single file
python lecture_processor.py --single /path/to/lecture.m4a

# Dry run (simulate without API calls)
python lecture_processor.py --dry-run

# Process at most N files
python lecture_processor.py --max-files 5

# Disable idempotency (reprocess existing files)
python lecture_processor.py --no-skip-existing

# Use a custom base directory
python lecture_processor.py --base /path/to/recordings
```

## Output Structure

For each processed lecture, the tool creates:

```
Lecture Recordings/
├── {Subject}/
│   ├── recordings/          # ← Place .m4a files here
│   ├── transcripts/          # ← Generated transcripts
│   │   └── {filename}_transcript_{timestamp}.txt
│   ├── notes/                # ← Generated notes
│   │   └── {filename}_notes_{timestamp}.md
│   └── processed/            # ← Moved audio files
│       └── {filename}_{timestamp}.m4a
└── _run_logs/                # ← Processing logs
    └── run_{timestamp}.jsonl
```

## How It Works

1. **File Discovery**: Scans subject directories for `.m4a` files
2. **Idempotency Check**: Skips files that already have transcripts/notes
3. **Transcription**: 
   - Compresses large files (>100MB) using ffmpeg if available
   - Sends audio to LemonFox AI API
   - Formats transcript with speaker labels and timestamps
4. **Note Generation**:
   - Uses OpenAI GPT-4 (falls back to GPT-4o-mini on rate limits)
   - Generates comprehensive markdown notes with LaTeX math support
5. **File Management**: Saves outputs and moves processed audio

## Cost-Saving Features

- **Transcript Preservation**: Transcripts are never deleted and reused when available
- **Idempotent Processing**: Automatically skips already-processed files
- **Smart Fallback**: Uses cheaper model (GPT-4o-mini) when rate limits are hit
- **Reuse Existing**: If a transcript exists for a file, it's reused instead of re-transcribing

## Configuration

Default settings can be modified in `lecture_processor.py`:

- `DEFAULT_BASE`: Base directory for lecture recordings (default: `~/Desktop/Lecture Recordings`)
- `DEFAULT_SUBJECTS`: List of subjects to process (default: `["AI", "VizML", "CV", "VIP"]`)
- `OPENAI_MODEL`: Primary model for note generation (default: `"gpt-4o"`)
- `OPENAI_FALLBACK_MODEL`: Fallback model (default: `"gpt-4o-mini"`)

## Troubleshooting

### Missing API Keys
- Ensure your `.env` file exists and contains both `LEMONFOX_API_KEY` and `OPENAI_API_KEY`
- The script will verify API keys before processing

### No Files Found
- Check that `.m4a` files are placed in `{subject}/recordings/` folders
- Verify the base directory path is correct

### API Errors
- Verify your API keys are valid and have sufficient credits
- Check your internet connection
- For large files, ensure `ffmpeg` is installed for compression

### Large File Issues
- Files over 100MB are automatically compressed if `ffmpeg` is available
- Install `ffmpeg`: `brew install ffmpeg` (macOS) or `apt-get install ffmpeg` (Linux)

## License

This project is provided as-is for educational and personal use.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Acknowledgments

- Uses [LemonFox AI](https://lemonfox.ai) for audio transcription
- Uses [OpenAI GPT-4](https://platform.openai.com) for note generation

