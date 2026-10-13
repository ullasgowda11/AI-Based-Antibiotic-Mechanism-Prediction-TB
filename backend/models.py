from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
import json

db = SQLAlchemy()

class Prediction(db.Model):
    """Model for storing TB detection predictions"""
    __tablename__ = 'predictions'

    id = db.Column(db.Integer, primary_key=True)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow, nullable=False, index=True)
    image_filename = db.Column(db.String(255))
    prediction_result = db.Column(db.Text)  # JSON string of full prediction data
    confidence_score = db.Column(db.Float, index=True)  # 0.00 to 1.00
    image_confidence = db.Column(db.Float)
    metabolomics_confidence = db.Column(db.Float)
    threshold = db.Column(db.Float, default=0.5)
    processing_time_ms = db.Column(db.Integer)  # Processing time in milliseconds
    is_approved = db.Column(db.Boolean, default=False)
    reviewer_notes = db.Column(db.Text)

    # Metabolomics data (optional - for audit trail)
    metabolomics_data = db.Column(db.Text)  # JSON string of metabolomics values

    def __init__(self, image_filename, prediction_data, metabolomics_data=None, processing_time=None):
        self.image_filename = image_filename
        self.prediction_result = json.dumps(prediction_data)
        self.confidence_score = prediction_data.get('confidence', 0.0)
        self.image_confidence = prediction_data.get('image_confidence', 0.0)
        self.metabolomics_confidence = prediction_data.get('metabolomics_confidence', 0.0)
        self.threshold = prediction_data.get('threshold', 0.5)
        self.processing_time_ms = processing_time
        self.is_approved = False
        if metabolomics_data:
            self.metabolomics_data = json.dumps(metabolomics_data)

    def to_dict(self):
        """Convert prediction to dictionary for API responses"""
        prediction_data = json.loads(self.prediction_result)
        result = {
            'id': self.id,
            'timestamp': self.timestamp.isoformat(),
            'filename': self.image_filename,
            'prediction': prediction_data.get('prediction'),
            'confidence': float(self.confidence_score),
            'image_confidence': float(self.image_confidence),
            'metabolomics_confidence': float(self.metabolomics_confidence),
            'threshold': float(self.threshold),
            'is_approved': self.is_approved,
            'reviewer_notes': self.reviewer_notes
        }
        if self.processing_time_ms:
            result['processing_time_ms'] = self.processing_time_ms
        return result

    def __repr__(self):
        return f'<Prediction {self.id}: {self.prediction_result[:50]}...>'

class SystemMetrics(db.Model):
    """Model for storing system performance metrics"""
    __tablename__ = 'system_metrics'

    id = db.Column(db.Integer, primary_key=True)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow, nullable=False, index=True)
    metric_type = db.Column(db.String(50), index=True)  # 'prediction_count', 'avg_confidence', etc.
    value = db.Column(db.Float)
    extra_data = db.Column(db.Text)  # JSON string for additional data

    def __init__(self, metric_type, value, metadata=None):
        self.metric_type = metric_type
        self.value = value
        if metadata:
            self.extra_data = json.dumps(metadata)

    def __repr__(self):
        return f'<SystemMetrics {self.metric_type}: {self.value}>'