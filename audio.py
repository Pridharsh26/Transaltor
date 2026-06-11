import sounddevice as sd
import soundfile as sf
import threading
import queue
import os
import numpy as np
from conversion import SpeechToText

SAMPLE_RATE = 16000
CHUNK_DURATION = 1.5  # Shorter chunks = faster processing & lower latency
NUM_CONVERSION_WORKERS = 3  # Parallel conversion threads for faster processing

# Queue to buffer audio chunks for conversion (smaller size for lower latency)
audio_queue = queue.Queue(maxsize=5)
stt = SpeechToText(model_size="tiny")  # Faster model (70x faster than medium)
stop_event = threading.Event()
chunk_index = 0
chunk_lock = threading.Lock()  # For thread-safe chunk indexing


def audio_capture_thread():
    """Continuously capture audio and push to queue (non-blocking, in-memory)"""
    global chunk_index
    print("Audio capture started...")
    
    try:
        while not stop_event.is_set():
            # Record audio chunk
            audio = sd.rec(
                int(CHUNK_DURATION * SAMPLE_RATE),
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype='float32'
            )
            
            # Wait for this chunk to complete
            sd.wait()
            
            # Push raw audio array to queue (no disk I/O = faster)
            try:
                with chunk_lock:
                    current_index = chunk_index
                    chunk_index += 1
                audio_queue.put((current_index, audio.copy()), timeout=0.5)
            except queue.Full:
                print("⚠️ Queue full - skipping chunk (conversion slower than capture)")
                
    except KeyboardInterrupt:
        print("\nAudio capture stopped.")
    finally:
        stop_event.set()


def conversion_thread(worker_id):
    """Continuously convert audio chunks from queue (in-memory processing)"""
    print(f"Conversion worker #{worker_id} started...")
    
    try:
        while not stop_event.is_set() or not audio_queue.empty():
            try:
                # Get audio chunk from queue with timeout
                chunk_index, audio_data = audio_queue.get(timeout=0.5)
                
                # Save to temp file for transcription
                temp_file = f"temp_{worker_id}.wav"
                sf.write(temp_file, audio_data, SAMPLE_RATE)
                
                # Transcribe
                print(f"[Worker #{worker_id}] Converting chunk {chunk_index}...", flush=True)
                text = stt.transcribe_audio(temp_file)
                
                print(f"[Chunk {chunk_index}]: {text}")
                print("-" * 60)
                
                # Clean up temp file
                if os.path.exists(temp_file):
                    os.remove(temp_file)
                    
                audio_queue.task_done()
                
            except queue.Empty:
                continue
                
    except KeyboardInterrupt:
        print(f"\nConversion worker #{worker_id} stopped.")
    finally:
        pass


def start_audio_capture():
    """Start continuous audio capture and conversion using threading"""
    print("Starting Translation System...")
    print(f"Using {NUM_CONVERSION_WORKERS} parallel conversion workers for faster processing")
    print("Press Ctrl+C to stop.\n")
    
    # Create and start capture thread
    capture = threading.Thread(target=audio_capture_thread, daemon=False)
    capture.start()
    
    # Create and start multiple conversion threads for parallel processing
    conversion_workers = []
    for i in range(NUM_CONVERSION_WORKERS):
        worker = threading.Thread(target=conversion_thread, args=(i,), daemon=False)
        worker.star
        t()
        conversion_workers.append(worker)
    
    try:
        # Wait for threads to complete
        capture.join()
        for worker in conversion_workers:
            worker.join()
    except KeyboardInterrupt:
        print("\n\nShutting down gracefully...")
        stop_event.set()
        capture.join(timeout=5)
        for worker in conversion_workers:
            worker.join(timeout=5)