"""Core speech-recognition listener utilities."""

import speech_recognition as sr


class SpeechListener:
    """Core speech recognizer that owns microphone capture and transcription."""

    def __init__(
        self,
        exit_keyword="exit",
        ambient_duration=0.2,
        listen_timeout=0.5,
        phrase_time_limit=5.0,
        recognizer=None,
        microphone_cls=None,
    ):
        self.exit_keyword = exit_keyword.lower()
        self.ambient_duration = float(ambient_duration)
        self.listen_timeout = float(listen_timeout) if listen_timeout is not None else None
        self.phrase_time_limit = float(phrase_time_limit) if phrase_time_limit is not None else None
        self.recognizer = recognizer or sr.Recognizer()
        self.microphone_cls = microphone_cls or sr.Microphone

    def open_microphone(self):
        """Return a microphone context manager for callers that manage their own loop."""
        return self.microphone_cls()

    def calibrate(self, source):
        """Adjust the recognizer to current ambient noise before listening."""
        self.recognizer.adjust_for_ambient_noise(source, duration=self.ambient_duration)

    def listen_once(self, source):
        """Capture one utterance from an already-open microphone source."""
        audio = self.recognizer.listen(
            source,
            timeout=self.listen_timeout,
            phrase_time_limit=self.phrase_time_limit,
        )
        text = self.recognizer.recognize_google(audio).lower()
        print("You said:", text)
        return text

    def transcribe_once(self):
        """Open the microphone, calibrate, and return one transcript."""
        with self.open_microphone() as source:
            self.calibrate(source)
            print("Listening...")
            return self.listen_once(source)

    def should_exit(self, text):
        """Return True when the transcript contains the configured exit keyword."""
        return self.exit_keyword in text

    def listen_forever(self):
        """Continuously transcribe until the exit keyword or Ctrl+C is received."""
        print(f"Listening continuously. Say '{self.exit_keyword}' to stop.")
        try:
            with self.open_microphone() as source:
                self.calibrate(source)
                while True:
                    try:
                        print("Listening...")
                        text = self.listen_once(source)
                    except sr.WaitTimeoutError:
                        continue
                    except sr.RequestError as exc:
                        print("Could not request results; {0}".format(exc))
                        continue
                    except sr.UnknownValueError:
                        print("Could not understand audio")
                        continue

                    if self.should_exit(text):
                        print("Exiting program...")
                        break
        except KeyboardInterrupt:
            print("Program terminated by user")
