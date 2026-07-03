#!/usr/bin/env python3
"""
Database initialization script for TB Detection System
Run this script to create and initialize the PostgreSQL database
"""

import os
import sys
from pathlib import Path

# Add the current directory to Python path
sys.path.insert(0, str(Path(__file__).parent))

from flask import Flask
from config import config
from models import db

def create_app(config_name='development'):
    """Create and configure the Flask application"""
    app = Flask(__name__)
    app.config.from_object(config[config_name])

    # Initialize database
    db.init_app(app)

    return app

def init_database():
    """Initialize the database with tables and initial data"""
    app = create_app()

    with app.app_context():
        print("Creating database tables...")
        db.create_all()
        print("✅ Database tables created successfully!")

        # Create indexes for better performance
        print("Creating database indexes...")
        try:
            # Index on timestamp for time-based queries
            db.engine.execute('CREATE INDEX IF NOT EXISTS idx_predictions_timestamp ON predictions (timestamp);')
            # Index on confidence_score for filtering
            db.engine.execute('CREATE INDEX IF NOT EXISTS idx_predictions_confidence ON predictions (confidence_score);')
            # Index on prediction_result for JSON queries
            db.engine.execute('CREATE INDEX IF NOT EXISTS idx_predictions_result ON predictions USING gin (to_tsvector(\'english\', prediction_result));')
            print("✅ Database indexes created successfully!")
        except Exception as e:
            print(f"⚠️  Warning: Could not create some indexes: {e}")

        print("🎉 Database initialization complete!")

if __name__ == '__main__':
    init_database()