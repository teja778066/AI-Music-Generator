import torch
import music21

print("PyTorch version:", torch.__version__)
print("Music21 installed successfully!")
from music21 import converter, note, stream
import os

# Load MIDI file
midi_file = converter.parse("dataset/ContrapunctusX.mid")

# Extract note sequences
note_sequence = []

for element in midi_file.flatten().notes:
    if isinstance(element, note.Note):
        note_sequence.append(element.nameWithOctave)

# Save preprocessed notes
os.makedirs("processed", exist_ok=True)

with open("processed/notes.txt", "w") as file:
    file.write(" ".join(note_sequence))

print("MIDI preprocessing completed!")
print("Total notes:", len(note_sequence))
import torch
import torch.nn as nn

# Load preprocessed notes
with open("processed/notes.txt", "r") as file:
    notes = file.read().split()

# Create vocabulary
unique_notes = sorted(set(notes))
note_to_number = {n: i for i, n in enumerate(unique_notes)}

# Convert notes into numbers
encoded_notes = [note_to_number[n] for n in notes]

# Prepare training sequences
sequence_length = 20

X = []
Y = []

for i in range(len(encoded_notes) - sequence_length):
    X.append(encoded_notes[i:i + sequence_length])
    Y.append(encoded_notes[i + sequence_length])

X = torch.tensor(X, dtype=torch.long)
Y = torch.tensor(Y, dtype=torch.long)

# Build LSTM model
class MusicLSTM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 64)
        self.lstm = nn.LSTM(64, 128, batch_first=True)
        self.fc = nn.Linear(128, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        output, _ = self.lstm(x)
        return self.fc(output[:, -1, :])

# Create model
model = MusicLSTM(len(unique_notes))

print("LSTM model created successfully!")
print("Vocabulary size:", len(unique_notes))
print("Training sequences:", len(X))
# Train the LSTM model

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 30

for epoch in range(epochs):
    optimizer.zero_grad()

    outputs = model(X)
    loss = criterion(outputs, Y)

    loss.backward()
    optimizer.step()

    if (epoch + 1) % 5 == 0:
        print(f"Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.4f}")

print("AI music model training completed!")
# Generate new music

model.eval()

# Start with the last 20 notes
generated = encoded_notes[-20:].copy()

for i in range(100):
    input_sequence = torch.tensor(
        [generated[-20:]], dtype=torch.long
    )

    with torch.no_grad():
        prediction = model(input_sequence)

    probabilities = torch.softmax(prediction[0], dim=0)
    next_note = torch.multinomial(probabilities, 1).item()

    generated.append(next_note)

# Convert numbers back into musical notes
new_music = stream.Stream()

for number in generated[-100:]:
    pitch = unique_notes[number]
    new_music.append(note.Note(pitch, quarterLength=1))

# Save generated music
new_music.write("midi", fp="generated_music.mid")

print("New AI music generated successfully!")
print("Saved as generated_music.mid")# Generate new music

model.eval()

# Start with the last 20 notes
generated = encoded_notes[-20:].copy()

for i in range(100):
    input_sequence = torch.tensor(
        [generated[-20:]], dtype=torch.long
    )

    with torch.no_grad():
        prediction = model(input_sequence)

    probabilities = torch.softmax(prediction[0], dim=0)
    next_note = torch.multinomial(probabilities, 1).item()

    generated.append(next_note)

# Convert numbers back into musical notes
new_music = stream.Stream()

for number in generated[-100:]:
    pitch = unique_notes[number]
    new_music.append(note.Note(pitch, quarterLength=1))

# Save generated music
new_music.write("midi", fp="generated_music.mid")

print("New AI music generated successfully!")
print("Saved as generated_music.mid")