import pyaudio
import threading
import time
import wave
import io

pa = pyaudio.PyAudio()
wf = wave.open('C:/Windows/Media/tada.wav', 'rb')
print('Init done')

def play():
    print('playing thread start')
    try:
        stream = pa.open(format=pa.get_format_from_width(wf.getsampwidth()), channels=wf.getnchannels(), rate=wf.getframerate(), output=True)
        data = wf.readframes(1024)
        while data:
            stream.write(data)
            data = wf.readframes(1024)
        print('playing thread done')
    except Exception as e:
        print(f"Error in thread: {e}")

threading.Thread(target=play).start()
time.sleep(3)
