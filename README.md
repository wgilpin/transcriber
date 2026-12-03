# AI-Powered Meeting Transcription & Summarization

This Python script automates the process of transcribing audio recordings of meetings, identifying different speakers, and generating concise summaries with actionable insights using a local Large Language Model (LLM).

It's designed for anyone who needs to process meeting audio efficiently, turning long recordings into structured, easy-to-read notes.

## Features

- **Accurate Transcription**: Uses NVIDIA's **Parakeet TDT** through **MLX**, which runs on the GPU and transcribes a half-hour meeting in under 20 seconds.
- **Speaker Diarization**: Employs **`pyannote.audio`** to distinguish between different speakers in the recording and label their dialogue.
- **LLM-Powered Insights**: Connects to a local **Ollama** instance to:

  - Generate a concise summary of the meeting.
  - Extract key decisions and action items.
  - Create a descriptive title for the notes file based on its content.

- **Interactive Speaker Naming**: An optional `--interactive` mode allows you to replace generic labels (e.g., `SPEAKER_01`) with actual names, with the script providing conversational context to help you identify who is who.
- **Intelligent Formatting**:

  - Merges consecutive lines from the same speaker to create clean, readable dialogue blocks.
  - Carefully handles `UNKNOWN` speakers to avoid incorrect merging.
  - Cleans up short, unassigned speech segments between known speakers.

- **Batch Processing**: Can process a single audio file or an entire directory of them in one go.
- **"What did I miss"**: During a meeting, a menu bar item summarises the last five minutes in about five seconds, so you can come back to a call without asking anyone to repeat themselves.

## Requirements

### Software

- Python 3.8+
- [Ollama](https://ollama.com/) installed and running locally.
- An LLM pulled via Ollama (the script is configured for `gemma4:26b` but can be changed).

  ```bash
  ollama pull gemma4:26b
  ```

- [PyTorch](https://pytorch.org/get-started/locally/)

### Python Packages

You can install the required packages using pip. It's recommended to do this in a virtual environment.

```bash
uv pip install torch torchvision torchaudio
uv pip install parakeet-mlx
uv pip install "pyannote.audio>=4.0"
uv pip install ollama
uv pip install python-dotenv
```

_Note: The `pyannote.audio` library may require you to accept user conditions on the Hugging Face Hub for the models it uses._

### API Keys

- **Hugging Face**: The `pyannote/speaker-diarization-community-1` model is gated. You need a Hugging Face account, an API token with "read" access, and you must accept the model's terms at <https://huggingface.co/pyannote/speaker-diarization-community-1> with that same account. There is no older model to fall back to - `pyannote.audio` 4 resolves the former `speaker-diarization-3.1` name to community-1 as well.

## Setup

1. **Clone or Download**: Place the `transcribe.py` script in your desired project directory.

2. **Install Dependencies**: Install the required Python packages as listed in the **Requirements** section above.

3. **Set Up Environment File**: Create a file named `.env` in the same directory as the script. This file will securely store your Hugging Face API token. Add your token to it like this:

  ```
  HF_API_TOKEN="hf_YourHuggingFaceApiTokenGoesHere"
  ```

4. **Ensure Ollama is Running**: Start the Ollama application or run `ollama serve` in your terminal to make the LLM available for the script.

## Usage

The script is run from the command line.

### Basic Command

```bash
python transcribe.py [path_to_audio_or_folder] [options]
```

### Arguments & Options

- `path` (required): The path to a single audio file (`.mp3`, `.wav`, `.m4a`) or a directory containing audio files.
- `--interactive` (optional): Enables interactive mode after processing. This will prompt you to assign names to the detected speakers.

### Examples

**1\. Process a Single Audio File**

This will transcribe, diarize, and generate a complete markdown file with a summary and title.

```bash
python transcribe.py "/path/to/your/meeting.mp3"
```

**2\. Process a Folder of Audio Files**

The script will iterate through all supported audio files in the specified directory.

```bash
python transcribe.py "./project_meetings/"
```

**3\. Process a File with Interactive Speaker Naming**

Use the `--interactive` flag to get a prompt to name speakers after the initial processing is complete.

```bash
python transcribe.py meeting.wav --interactive
```

The script will first create a base markdown file. Then, it will show you snippets of conversation for each speaker (`SPEAKER_00`, `SPEAKER_01`, etc.) and ask you to provide a name. Once done, it will update the transcript, regenerate the summary and action items with the correct names, and rename the file.

**4\. Re-run Naming on an Already Processed File**

If you have an output `.md` file and want to rename the speakers, just run the script again with the `--interactive` flag on the original audio file. The script will detect the existing markdown file and initiate the renaming process.

```bash
# If meeting.md already exists...
python transcribe.py meeting.wav --interactive
```

## How It Works: The Processing Pipeline

1. **Transcription**: The audio is first transcribed by **Parakeet** to generate text with word-level timestamps.
2. **Diarization**: **`pyannote.audio`** analyzes the audio to determine _who_ spoke and _when_, creating a timeline of speaker segments.
3. **Combination & Cleanup**: The script merges the transcription with the diarization data, assigning a speaker label to each word. It then runs cleanup routines to fix short `UNKNOWN` segments that occur between two turns from the same speaker.
4. **Formatting**: The raw data is formatted into a readable transcript, merging consecutive dialogue from the same speaker into a single block.
5. **LLM Enhancement**:

  - The full transcript is sent to **Ollama** to generate a summary and a list of action items.
  - This summary is then sent back to Ollama to generate a descriptive filename.

6. **Final Output**: A single markdown (`.md`) file is created, containing the summary, action items, attendee list (if named), and the full transcript.

## Configuration

The following models can be configured at the top of the `transcribe.py` script:

- `ASR_MODEL`: The speech recognition model (e.g., `mlx-community/parakeet-tdt-0.6b-v3`).
- `DIARIZATION_MODEL`: The Pyannote diarization model from Hugging Face.
- `OLLAMA_MODEL`: The model name to be used with your local Ollama instance.


## Starting at login

`build.sh` leaves the menu bar app in `detector/`, and nothing installs it
anywhere else, because the app reads `meetingd` and `Capture.app` from its own
directory. A LaunchAgent that opens the bundle by path therefore keeps working
across rebuilds, while an entry in Login Items can lose the app, because
`build.sh` deletes the bundle and signs a new one every time.

Write `~/Library/LaunchAgents/com.bgilpin.meetingnotes.plist` with the path
changed to your own checkout:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>com.bgilpin.meetingnotes</string>
  <key>ProgramArguments</key>
  <array>
    <string>/usr/bin/open</string>
    <string>-a</string>
    <string>/Users/you/Projects/meeting-notes/detector/MeetingNotes.app</string>
  </array>
  <key>RunAtLoad</key>
  <true/>
</dict>
</plist>
```

Load it once, and it starts the app at every login after that:

```bash
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.bgilpin.meetingnotes.plist
```

`open -a` hands the bundle to LaunchServices instead of a direct exec of the
binary, so the app keeps its bundle identity and the microphone, audio and
calendar prompts are attributed to `com.bgilpin.meetingnotes` rather than to
launchd. The job is one shot: `launchctl print gui/$(id -u)/com.bgilpin.meetingnotes`
reports `state = not running` with `last exit code = 0` once `open` has handed
the app over, which is success and not a crash.

There is no `KeepAlive`, so **Quit** in the menu stays quit until you log in
again. To stop the app from starting at all:

```bash
launchctl bootout gui/$(id -u)/com.bgilpin.meetingnotes
```

Two things this does not solve. The agent runs at login rather than at boot,
because a menu bar needs a window server session to appear in. A rebuild
changes the ad-hoc signature, so macOS asks again for microphone, screen
recording and calendar access, and the agent itself survives it by naming a
path rather than a signature.

## What did I miss

While a meeting records, the menu bar app runs a worker that answers one
question: what is this conversation about right now? Pick **What did I miss…**
and a panel shows a short paragraph about five seconds later.

### How it reads a meeting that has not finished

The recording is already on disk and still growing, so nothing is cut into
segments. `catchup.py` seeks to the last five minutes of `far.wav` and
`mic.wav` by byte offset, worked out from the size of the file rather than the
length in the WAV header, which stays stale until capture closes it. Both files
end at the present moment whatever time each one started, so the two tails
cover the same window and no clock has to line them up.

Neither track is diarized. The mic is you by definition and the far track is
everyone else, which is enough to label a five minute excerpt, and it leaves
out the slowest model in the pipeline. A track with nothing above -40 dBFS is
skipped rather than transcribed, which is the usual case for your own mic at
the moment you ask what you missed.

### Why the worker only lives for the meeting

`meetingd` starts the worker when capture starts and stops it when capture
stops, so Parakeet and the LLM occupy memory during a call and never between
calls. The model load overlaps the first minute of the meeting, and the LLM is
warmed with a throwaway prompt at startup, so the first press costs the same as
the tenth. If capture dies without `meetingd` noticing, the worker sees the
dead pidfile and exits on its own.

The batch pass that writes the notes holds off while any capture is live,
because two copies of Parakeet on the GPU is the one way this feature could
spoil the recording it depends on.

### Models

| Path | Model | Resident | Answer |
|---|---|---|---|
| Live catch-up | `ifm/k2-horizon:3.7b` | 4.7 GB | ~5s |
| Meeting notes | `gemma4:26b` | 19 GB | after the call |

The catch-up model is small because it stays loaded through the whole meeting
next to Parakeet, Chrome and the video stream. `gemma4:26b` answers the same
question slightly faster, but holding 19 GB for an hour to save a second is the
wrong trade on a 48 GB machine. Thinking is switched off: with it on, both
small models spend their entire token budget reasoning and one never reaches an
answer at all.

```bash
ollama pull ifm/k2-horizon:3.7b
```

### Running the worker by hand

```bash
python session_watch.py --live ~/Documents/Recordings/meetingd/<session> --me Bill
```

Then `touch <session>/catchup.request` and read the `catchup-<time>.md` it
writes next to it. The app does exactly this, and watches `worker.alive` to
tell a worker that died from one that is still thinking.
