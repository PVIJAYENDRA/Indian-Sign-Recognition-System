# app.py - FastAPI web application for action recognition from uploaded videos
# This script defines a FastAPI web application that allows users to upload videos
# and get action recognition predictions using a pre-trained LSTM model.

from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse
from tempfile import NamedTemporaryFile
import os
import skvideo.io
import uvicorn
import numpy as np
import traceback
import shutil

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM,Dense

from helper_functions import convert_video_to_pose_embedded_np_array

try:
    import multipart
except ImportError:
    raise RuntimeError(
        'Form data requires "python-multipart" to be installed.\n'
        'You can install "python-multipart" with:\n\n'
        'pip install python-multipart\n'
    )

app = FastAPI()

actions=np.array(["Hello","How are you","thank you"])

def initialize_model():
    """ Initializes lstm model and loads the trained model weight  """
    model = Sequential()
    model.add(LSTM(64,return_sequences=True, activation='relu', input_shape=(45,258)))
    model.add(LSTM(128,return_sequences=True, activation = 'relu'))
    model.add(LSTM(256,return_sequences=True,activation="relu"))
    model.add(LSTM(64, return_sequences = False,activation='relu'))
    model.add(Dense(64,activation='relu'))
    model.add(Dense(32,activation = 'relu'))
    model.add(Dense(actions.shape[0],activation='softmax'))

    print(model.summary())
    model.compile(optimizer = 'Adam',loss='categorical_crossentropy',metrics=['categorical_accuracy'])

    model.load_weights(r"C:\\Users\\vijay\\Downloads\\sign_language\\Indian-Sign-Language-Recognition\\lstm-model\\170-0.83.hdf5")

    return model

model = initialize_model()

@app.post("/upload-video/")
def upload_video(file: UploadFile = File(...)):
    """ adds video format to video recieved from server and predicts the action made in the video with the trained model 
        returns : the prediction action"""
    video_format = os.path.splitext(file.filename)[1]

    # Check if the video format is valid (you might want to check against a list of accepted formats)
    if video_format not in ['.mp4', '.avi', '.mov']:
        return {"error": "Invalid video format"}

    # Save the uploaded video with the correct extension
    temp = NamedTemporaryFile(suffix=video_format, delete=False)
    try:
        try:
            contents = file.file.read()
            with temp as f:
                f.write(contents);

            print(temp.name)
            try:
                out_np_array=convert_video_to_pose_embedded_np_array(temp.name,remove_input=False)
            except Exception as ffmpeg_error:
                if "ffmpeg" in str(ffmpeg_error).lower():
                    print("FFmpeg error:", ffmpeg_error)
                    return {"error": "FFmpeg is required for video processing. Please install FFmpeg and add it to your system PATH."}
                raise

            prediction=model.predict(np.expand_dims(out_np_array,axis=0))
            arg_pred=np.argmax(prediction,axis=1)
            
        except Exception as e:
            print("Upload error:", e)
            traceback.print_exc()
            return {"error": f"There was an error uploading the file: {str(e)}"}
        finally:
            file.file.close()
    except Exception as e:
        print("Processing error:", e)
        traceback.print_exc()
        return {"error": f"There was an error processing the file: {str(e)}"}
    finally:
        os.remove(temp.name)
        
    return {"prediction": str(actions[arg_pred[0]])}

@app.get("/")
def root():
    return {"message": "Indian Sign Language Recognition API is running."}

@app.get("/test/")
def test():
    return "working"

@app.get("/upload", response_class=HTMLResponse)
def upload_form():
    return """
    <html>
        <body>
            <h2>Upload a video for sign language recognition</h2>
            <form id="uploadForm" action="/upload-video/" enctype="multipart/form-data" method="post">
                <input name="file" type="file" accept="video/mp4,video/avi,video/mov">
                <input type="submit">
            </form>
            <div id="result"></div>
            <script>
                document.getElementById('uploadForm').onsubmit = async function(e) {
                    e.preventDefault();
                    const formData = new FormData(this);
                    const response = await fetch('/upload-video/', {
                        method: 'POST',
                        body: formData
                    });
                    const result = await response.json();
                    document.getElementById('result').innerText = "Prediction: " + (result.prediction || result.error || result.message || "");
                };
            </script>
        </body>
    </html>
    """

if __name__ == "__main__":
    # Comment out or remove the FFmpeg check below:
    # if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
    #     raise RuntimeError(
    #         "FFmpeg and ffprobe are required for video processing. "
    #         "Please install FFmpeg and add it to your system PATH."
    #     )
    uvicorn.run(app, host="127.0.0.1", port=8000)