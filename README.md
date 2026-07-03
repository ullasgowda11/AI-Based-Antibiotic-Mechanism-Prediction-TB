# AI-Powered Tuberculosis Detection System

A multimodal machine learning system that combines microscopy image analysis with blood metabolomics data for accurate tuberculosis detection and risk assessment.

## Features

- **Multimodal Analysis**: Combines CNN-based image analysis with machine learning-based metabolomics analysis
- **Real-time Processing**: Fast analysis with confidence scoring
- **User-friendly Interface**: Modern web interface with drag-and-drop file upload
- **Persistent History**: Database-backed analysis history for comparison and analytics
- **Backend Status Monitoring**: Real-time connection status to analysis server
- **PostgreSQL Database**: Robust data persistence for medical records

## System Architecture

### Frontend (React + Tailwind CSS)
- Modern web interface for data input and result visualization
- Real-time backend connectivity monitoring
- File upload with validation
- Interactive results display with confidence breakdowns
- Database-integrated history tracking

### Backend (Flask + TensorFlow/scikit-learn + PostgreSQL)
- RESTful API for multimodal analysis
- PostgreSQL database for persistent storage
- Pre-trained machine learning models:
  - **Image Model**: Random Forest classifier trained on microscopy image features (84.5% accuracy)
  - **Metabolomics Model**: Random Forest classifier trained on blood metabolite data (87.4% accuracy)
- Robust error handling and validation

## Installation & Setup

### Prerequisites
- Python 3.8+ (Note: TensorFlow not available for Python 3.14, using scikit-learn models)
- Node.js 16+ (for React development)
- PostgreSQL 12+ (database server)
- Modern web browser

### Database Setup

**Development (SQLite - Recommended for getting started):**
```bash
cd backend
python init_db.py  # Creates SQLite database automatically
```

**Production (PostgreSQL - Recommended for production):**

1. **Install PostgreSQL:**
   - **Windows**: Download from [postgresql.org](https://www.postgresql.org/download/windows/)
   - **macOS**: `brew install postgresql`
   - **Ubuntu**: `sudo apt install postgresql postgresql-contrib`

2. **Start PostgreSQL service:**
   - **Windows**: Start PostgreSQL from Services panel
   - **macOS**: `brew services start postgresql`
   - **Ubuntu**: `sudo systemctl start postgresql`

3. **Run database setup script:**
   ```bash
   cd backend
   python setup_db.py  # Creates database, user, and .env file
   ```

4. **Or set up manually:**
   ```bash
   # Connect to PostgreSQL as superuser
   psql -U postgres

   # Create database and user
   CREATE DATABASE tb_detection;
   CREATE USER tb_user WITH PASSWORD 'your_password';
   GRANT ALL PRIVILEGES ON DATABASE tb_detection TO tb_user;
   \q
   ```

   Then create a `.env` file in the backend directory:
   ```env
   DATABASE_URL=postgresql://tb_user:your_password@localhost:5432/tb_detection
   FLASK_ENV=production
   SECRET_KEY=your-secret-key
   ```

### Backend Setup

1. **Navigate to backend directory:**
   ```bash
   cd backend
   ```

2. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Initialize database tables:**
   ```bash
   python init_db.py
   ```

4. **Start the Flask server:**
   ```bash
   python app.py
   ```

### Frontend Setup

1. **Install Node.js dependencies:**
   ```bash
   npm install
   ```

2. **Start the development server:**
   ```bash
   npm start
   ```

## API Endpoints

The backend provides the following REST API endpoints:

- `POST /predict` - Run multimodal TB detection analysis
- `GET /history` - Retrieve prediction history with filtering
- `GET /stats` - Get prediction statistics and analytics
- `DELETE /history` - Clear prediction history (admin function)
- `GET /health` - Health check with database status

See `backend/README.md` for detailed API documentation.
   The API will be available at `http://127.0.0.1:5000`

### Frontend Setup

1. **Install Node.js dependencies:**
   ```bash
   npm install
   ```

2. **Start the development server:**
   ```bash
   npm run dev
   ```
   The frontend will be available at `http://localhost:5173` (or similar)

## Usage

### Data Input Requirements

#### Microscopy Images
- **Format**: JPG, PNG
- **Type**: Tuberculosis microscopy slides
- **Size**: Recommended 224x224 pixels or larger

#### Metabolomics Data
Enter blood metabolite concentrations:
- **Glucose**: mmol/L (typical range: 4.0-6.0)
- **Lactate**: mmol/L (typical range: 0.5-2.0)
- **Creatinine**: mg/dL (typical range: 0.6-1.2)
- **Alanine**: µmol/L (typical range: 200-400)
- **Citrate**: µmol/L (typical range: 100-200)

### Analysis Process

1. **Upload Image**: Drag and drop or browse for microscopy image
2. **Enter Metabolomics Data**: Fill in the metabolite concentration fields
3. **Run Analysis**: Click "Run TB Detection" button
4. **View Results**: See combined confidence score and individual model contributions

### API Endpoints

#### GET /health
Check server status and model loading.

**Response:**
```json
{
  "status": "API is running",
  "version": "1.0.0",
  "models_loaded": true
}
```

#### POST /predict
Run multimodal tuberculosis detection.

**Request:** Multipart form data
- `image`: Microscopy image file (JPG/PNG)
- `metabolomics`: CSV file with metabolite data

**CSV Format:**
```csv
glucose,lactate,creatinine,alanine,citrate
5.6,1.8,0.9,350,55
```

**Response:**
```json
{
  "prediction": "Tuberculosis Detected",
  "confidence": 0.773,
  "image_confidence": 0.850,
  "metabolomics_confidence": 0.991,
  "threshold": 0.5
}
```

## Model Performance

### Image Model
- **Algorithm**: Random Forest Classifier
- **Features**: Statistical metrics, GLCM texture features, edge detection
- **Training Data**: 2,000 synthetic microscopy images
- **Accuracy**: 84.5%
- **AUC**: 0.915

### Metabolomics Model
- **Algorithm**: Random Forest Classifier
- **Features**: 5 metabolite concentrations
- **Training Data**: 5,000 synthetic metabolomics samples
- **Accuracy**: 87.4%
- **AUC**: 0.946

## Important Notes

### Medical Disclaimer
⚠️ **This system is for research and clinical decision support only. It is NOT a substitute for professional medical diagnosis.**

- Always consult qualified medical professionals for tuberculosis diagnosis
- This tool should be used as part of a comprehensive diagnostic workflow
- Results should be interpreted by trained healthcare providers

### Technical Limitations
- Models trained on synthetic data for demonstration
- Performance may vary with real clinical data
- Requires backend server to be running for analysis

## Development

### Training New Models
To retrain the models with new data:

1. **Image Model:**
   ```bash
   cd backend
   python train_image.py
   ```

2. **Metabolomics Model:**
   ```bash
   cd backend
   python train_metabolomics.py
   ```

### Adding New Features
- Frontend components are in `frontend.js`
- Backend API endpoints in `backend/app.py`
- Model training scripts in `backend/train_*.py`

## License

This project is for educational and research purposes. Please ensure compliance with relevant medical data privacy regulations (HIPAA, GDPR, etc.) when deploying in clinical environments.