import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import edge_tts
import asyncio
import sys
import os
from PyQt6.QtWidgets import QApplication, QWidget, QVBoxLayout, QTextEdit, QPushButton, QMessageBox
from pydub import AudioSegment

model_path = "D:\\Projects\\TTS\\emotion_detection_model"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)
model.load_state_dict(torch.load(f"{model_path}/model_weights.pth", map_location=torch.device('cpu')))
model.eval()


emotion_settings = {
    "joy": {"pitch": "+8Hz", "speed": "+23%"},
    "sadness": {"pitch": "-8Hz", "speed": "-18%"},
    "anger": {"pitch": "-4Hz", "speed": "+20%"},
    "neutral": {"pitch": "+0Hz", "speed": "+0%"},
    "fear": {"pitch": "+10Hz", "speed": "+32%"},
    "disgust": {"pitch": "-6Hz", "speed": "-15%"},
    "surprise": {"pitch": "+12Hz", "speed": "+35%"},
}


def detect_emotion(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
    
    logits = outputs.logits
    probabilities = torch.nn.functional.softmax(logits, dim=-1)  

    temperature = 0.8
    scaled_probs = torch.exp(probabilities / temperature)
    scaled_probs /= torch.sum(scaled_probs)

    avg_probs = torch.mean(scaled_probs, dim=0)

    labels = ["joy", "sadness", "anger", "neutral", "fear", "disgust", "surprise"]
    predicted_idx = torch.argmax(avg_probs).item()
    return labels[predicted_idx] if predicted_idx < len(labels) else "neutral"

def split_text(text, max_length=250):
    sentences = text.split(". ")
    chunks = []
    current_chunk = ""

    for sentence in sentences:
        if len(current_chunk) + len(sentence) < max_length:
            current_chunk += sentence + ". "
        else:
            chunks.append(current_chunk.strip())
            current_chunk = sentence + ". "

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks


async def text_to_speech(text):
    emotion = detect_emotion(text)
    settings = emotion_settings.get(emotion, emotion_settings["neutral"])
    
    text_chunks = split_text(text)

    part_files = []
    
    for i, chunk in enumerate(text_chunks):
        temp_filename = f"part_{i}.mp3"
        tts = edge_tts.Communicate(
            chunk, voice="en-US-JennyNeural", rate=settings["speed"], pitch=settings["pitch"]
        )
        await tts.save(temp_filename)
        part_files.append(temp_filename)

    final_audio = AudioSegment.empty()
    for part in part_files:
        final_audio += AudioSegment.from_file(part)

    final_audio.export("output.mp3", format="mp3")

    for part in part_files:
        os.remove(part)

    print("Speech saved as output.mp3")


class TTSApp(QWidget):
    def __init__(self):
        super().__init__()
        self.initUI()

    def initUI(self):
        self.setWindowTitle("Text-to-Speech App")
        self.setGeometry(200, 200, 400, 300)
        
        layout = QVBoxLayout()
        
        self.text_input = QTextEdit(self)
        self.text_input.setPlaceholderText("Enter text here...")
        layout.addWidget(self.text_input)

        self.generate_button = QPushButton("Generate Speech", self)
        self.generate_button.clicked.connect(self.generate_speech)
        layout.addWidget(self.generate_button)

        self.setLayout(layout)

    def generate_speech(self):
        text = self.text_input.toPlainText().strip()
        if not text:
            QMessageBox.warning(self, "Error", "Please enter text to generate speech.")
            return

        asyncio.run(text_to_speech(text))
        QMessageBox.information(self, "Success", "Speech generated successfully!")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = TTSApp()
    window.show()
    sys.exit(app.exec())
