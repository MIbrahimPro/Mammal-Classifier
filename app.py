import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import json

# 1. DEFINE THE MODEL CLASS
class Classifier(nn.Module):
    def __init__(self, num_classes):
        super(Classifier, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 48, 3, padding=1)
        self.conv4 = nn.Conv2d(48, 64, 3, padding=1)
        self.conv5 = nn.Conv2d(64, 80, 3, padding=1)
        self.pool = nn.MaxPool2d(2,2)
        self.fc1 = nn.Linear(4*4*80, 980)
        self.fc2 = nn.Linear(980, 123)
        self.fc3 = nn.Linear(123, num_classes)
        self.dropout = nn.Dropout(p=0.25)
        self.batchn1 = nn.BatchNorm2d(16)
        self.batchn2 = nn.BatchNorm2d(32)
        self.batchn3 = nn.BatchNorm2d(48)
        self.batchn4 = nn.BatchNorm2d(64)
        self.batchn5 = nn.BatchNorm2d(80)

    def forward(self, x):
        x = self.pool(F.relu(self.batchn1(self.conv1(x))))
        x = self.pool(F.relu(self.batchn2(self.conv2(x))))
        x = self.pool(F.relu(self.batchn3(self.conv3(x))))
        x = self.pool(F.relu(self.batchn4(self.conv4(x))))
        x = self.pool(F.relu(self.batchn5(self.conv5(x))))
        x = torch.flatten(x, 1)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.dropout(F.relu(self.fc2(x)))
        x = F.log_softmax(self.fc3(x), dim=1)
        return x

# 2. APP SETUP (Caching the model so it doesn't reload on every click)
@st.cache_resource
def load_model():
    with open("class_names.json") as f:
        class_names = json.load(f)
    model = Classifier(num_classes=len(class_names))
    model.load_state_dict(torch.load("mammals_cnn.pt", map_location="cpu"))
    model.eval()
    return model, class_names

model, class_names = load_model()

st.title("🐾 Mammals Classifier (Multiple Uploads)")

# 3. PREDICTION LOGIC
transform = transforms.Compose([
    transforms.Resize((140, 140)),
    transforms.Grayscale(),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# KEY CHANGE: accept_multiple_files=True
uploaded_files = st.file_uploader("Upload images", type=["jpg","png","jpeg"], accept_multiple_files=True)

if uploaded_files:
    st.write(f"Processing {len(uploaded_files)} images...")
    
    # Iterate through each file
    for uploaded_file in uploaded_files:
        # Create a visual separator for each image
        with st.container():
            col1, col2 = st.columns([1, 2])
            
            img_orig = Image.open(uploaded_file)
            
            # Model Processing
            img_tensor = transform(img_orig).unsqueeze(0)
            with torch.no_grad():
                output = model(img_tensor)
                # Get probability for confidence (optional but helpful)
                probs = torch.exp(output) 
                conf, pred = torch.max(probs, 1)
                animal_name = class_names[pred.item()]

            # Display results side-by-side
            with col1:
                st.image(img_orig, use_container_width=True)
            with col2:
                st.subheader(f"Result: **{animal_name}**")
                st.write(f"Confidence Score: {conf.item():.2%}")
            
            st.divider() # Draw a line between items