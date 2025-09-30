# Smart SurveyLens

Smart SurveyLens is a comprehensive surveillance system designed to enhance video analysis through advanced AI functionalities. This application leverages Streamlit for an intuitive user interface and integrates Hugging Face APIs for powerful backend processing.

## Project Structure

```
smart-surveylens/
├── streamlit_app/               # Streamlit frontend
│   ├── Home.py                  # Main dashboard and navigation
│   ├── SummaryTab.py            # Video summarization interface
│   ├── UpscaleTab.py            # Video upscaling interface
│   ├── AnomalyTab.py            # Anomaly detection interface
│   ├── AlertsTab.py             # Email and voice alert management
│   └── utils/                   # Shared UI components
│       └── layout.py
│
├── backend/                     # Core AI logic
│   ├── summarizer.py            # Video summarization logic
│   ├── upscaler.py              # Video upscaling logic
│   ├── anomaly_detector.py      # Anomaly detection logic
│   ├── email_alert.py           # Email notification integration
│   ├── voice_alert.py           # Voice alert generation
│   └── huggingface_client.py    # Hugging Face API wrapper
│
├── assets/                      # Sample videos and audio alerts
│
├── .env                         # Environment variables
├── requirements.txt             # Project dependencies
├── README.md                    # Project documentation
└── run_app.py                   # Launch Streamlit app
```

## Features

1. **Video Summarization**: Users can upload videos to extract key frames and generate natural language summaries using Hugging Face captioning models.
2. **Video Upscaling**: Enhance the resolution of video frames with advanced super-resolution models.
3. **Anomalous Activity Detection**: Detect and classify suspicious behaviors in videos using pose estimation techniques.
4. **Email Alerts**: Receive email notifications for detected anomalies.
5. **Voice Alerts**: Generate audio warnings using text-to-speech models.

## Setup Instructions

1. Clone the repository:
   ```
   git clone <repository-url>
   cd smart-surveylens
   ```

2. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Set up your environment variables in the `.env` file. Include your Hugging Face API key and EmailJS credentials.

4. Run the application:
   ```
   python run_app.py
   ```

## Usage

- Navigate through the tabs to access different functionalities.
- Upload videos in the respective tabs to utilize summarization, upscaling, and anomaly detection features.
- Configure email and voice alerts in the Alerts tab.

## Contributing

Contributions are welcome! Please open an issue or submit a pull request for any enhancements or bug fixes.

## License

This project is licensed under the MIT License. See the LICENSE file for more details.