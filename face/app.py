from flask import Flask, render_template, request, Response, url_for
import cv2
import numpy as np
import tensorflow as tf
import os

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


model = tf.keras.models.load_model("best_model.h5")


face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


image_size = 224
age_labels = ["0-29", "30-59", "60+"]
gender_labels = ["Male", "Female"]


camera = cv2.VideoCapture(0)

def detect_and_predict(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face_img = frame[y:y+h, x:x+w]
        resized = cv2.resize(face_img, (image_size, image_size))
        resized = resized.astype("float32") / 255.0
        resized = np.expand_dims(resized, axis=0)

        gender_pred, age_pred = model.predict(resized, verbose=0)
        gender_text = gender_labels[np.argmax(gender_pred)]
        age_text = age_labels[np.argmax(age_pred)]
        label = f"{gender_text}, {age_text}"

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 0), 2)
    return frame

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST' and 'image' in request.files:
        file = request.files['image']
        if file:
            
            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)

            
            img = cv2.imread(filepath)
            img = detect_and_predict(img)
            output_filename = "result_" + file.filename
            output_path = os.path.join(UPLOAD_FOLDER, output_filename)
            cv2.imwrite(output_path, img)

            
            result_url = url_for('static', filename=f'uploads/{output_filename}')
            return render_template('result.html', result_image=result_url)

    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    def generate():
        while True:
            ret, frame = camera.read()
            if not ret:
                break
            frame = detect_and_predict(frame)
            _, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True)
