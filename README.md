# cartoon_identifier

A small Flask web app that identifies and describes cartoon characters from uploaded images using Google Gemini (`gemini-3.5-flash-lite`) via the `google-genai` SDK.

## Features
- Upload JPG, PNG, or WEBP images (up to 12 MB) with an instant preview.
- Validates images with Pillow, corrects EXIF orientation, resizes to a maximum of 1024 px, strips hidden metadata (including location/EXIF), and converts to JPEG in memory (no permanent storage).
- Returns structured JSON using a Pydantic schema with:
  1. `cartoon_name`
  2. `is_cartoon`
  3. `what_it_shows`
  4. `character_type`
  5. `confidence` (`High`, `Medium`, or `Low`)
  6. `appearance`
  7. `colors`
  8. `clothing`
  9. `expressions`
  10. `accessories`
  11. `possible_origin`
  12. `description`
- Clear error messages for invalid files, files over 12 MB, missing internet connection, Gemini free-tier limits (`429`), and missing API keys.

## Setup (Windows CMD)
```cmd
cd /d cartoon_identifier
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the project folder:
```env
GEMINI_API_KEY=your_api_key_here
```

Run the app:
```cmd
python app.py
```
Then open `http://127.0.0.1:5000` in your browser.
