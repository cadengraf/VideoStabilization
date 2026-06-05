"""Hold-to-talk wrapper around the core speech listener."""

import threading

from pynput import keyboard
import speech_recognition as sr

from speech_to_text.core import SpeechListener


class HoldToTalkController:
    """Keyboard-driven wrapper that enables a SpeechListener only while a key is held."""

    def __init__(self, listener=None, hold_key="l"):
        self.listener = listener or SpeechListener()
        self.hold_key = hold_key.lower()
        self._hold_event = threading.Event()
        self._stop_event = threading.Event()
        self._keyboard_listener = None

    def _matches_hold_key(self, key):
        """Return True when the pynput key event matches the configured hold key."""
        try:
            return key.char is not None and key.char.lower() == self.hold_key
        except AttributeError:
            return False

    def _on_press(self, key):
        """Mark the controller as active when the hold key is pressed."""
        if self._matches_hold_key(key):
            self._hold_event.set()

    def _on_release(self, key):
        """Pause transcription when the hold key is released."""
        if self._matches_hold_key(key):
            self._hold_event.clear()

    def start_key_listener(self):
        """Start the background keyboard hook used to track the hold key."""
        if self._keyboard_listener is not None:
            return
        self._keyboard_listener = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)
        self._keyboard_listener.start()

    def stop_key_listener(self):
        """Stop the keyboard hook and clear any held-key state."""
        if self._keyboard_listener is not None:
            self._keyboard_listener.stop()
            self._keyboard_listener = None
        self._hold_event.clear()

    def is_hold_active(self):
        """Return True when the configured hold key is currently pressed."""
        return self._hold_event.is_set()

    def listen_while_held(self):
        """Run the transcription loop only while the hold key remains pressed."""
        print(f"Hold '{self.hold_key}' to listen. Say '{self.listener.exit_keyword}' to stop.")
        self.start_key_listener()

        try:
            with self.listener.open_microphone() as source:
                self.listener.calibrate(source)
                while not self._stop_event.is_set():
                    if not self._hold_event.wait(timeout=0.1):
                        continue

                    print("Listening...")
                    try:
                        text = self.listener.listen_once(source)
                    except sr.WaitTimeoutError:
                        continue
                    except sr.RequestError as exc:
                        print("Could not request results; {0}".format(exc))
                        continue
                    except sr.UnknownValueError:
                        print("Could not understand audio")
                        continue

                    if self.listener.should_exit(text):
                        print("Exiting program...")
                        self._stop_event.set()
        except KeyboardInterrupt:
            print("Program terminated by user")
        finally:
            self.stop_key_listener()

    def transcribe_once_while_held(self, refresh_callback=None):
        """Wait for the hold key, record while held, and return the transcript on release."""
        print(f"Hold '{self.hold_key}' to speak your prompt, then release it to continue.")
        self.start_key_listener()

        try:
            with self.listener.open_microphone() as source:
                self.listener.calibrate(source)
                while True:
                    if refresh_callback is not None:
                        refresh_callback()
                    if not self._hold_event.wait(timeout=0.1):
                        continue
                    print("Listening...")
                    frames = []
                    heard_audio = False

                    while self._hold_event.is_set():
                        if refresh_callback is not None:
                            refresh_callback()
                        chunk = source.stream.read(source.CHUNK)
                        frames.append(chunk)
                        if chunk and any(chunk):
                            heard_audio = True

                    if not frames or not heard_audio:
                        print("No speech captured. Hold the key and try again.")
                        continue

                    audio = sr.AudioData(b"".join(frames), source.SAMPLE_RATE, source.SAMPLE_WIDTH)
                    try:
                        text = self.listener.recognizer.recognize_google(audio).lower()
                    except sr.RequestError as exc:
                        print("Could not request results; {0}".format(exc))
                        continue
                    except sr.UnknownValueError:
                        print("Could not understand audio. Hold the key and try again.")
                        continue

                    print("You said:", text)
                    return text
        except KeyboardInterrupt:
            print("Program terminated by user")
            raise
        finally:
            self.stop_key_listener()
