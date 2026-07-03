#!/usr/bin/env python3
"""
Database Setup Script for TB Detection System
This script helps set up PostgreSQL database and user for the application.
"""

import os
import sys
import subprocess
import getpass
from pathlib import Path

def run_psql_command(command, dbname=None, user=None):
    """Run a PostgreSQL command using psql"""
    cmd = ['psql']

    if user:
        cmd.extend(['-U', user])

    if dbname:
        cmd.extend(['-d', dbname])

    cmd.extend(['-c', command])

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return result.stdout.strip()
    except subprocess.CalledProcessError as e:
        print(f"❌ PostgreSQL command failed: {e}")
        print(f"Error output: {e.stderr}")
        return None

def check_postgresql():
    """Check if PostgreSQL is installed and running"""
    try:
        result = subprocess.run(['pg_isready'], capture_output=True, text=True)
        if result.returncode == 0:
            print("✅ PostgreSQL is running")
            return True
        else:
            print("❌ PostgreSQL is not running")
            return False
    except FileNotFoundError:
        print("❌ PostgreSQL client tools not found. Please install PostgreSQL.")
        return False

def setup_database():
    """Main database setup function"""
    print("🩺 TB Detection System - Database Setup")
    print("=" * 50)

    # Check PostgreSQL
    if not check_postgresql():
        print("\n📋 To install PostgreSQL:")
        print("   Windows: Download from https://www.postgresql.org/download/windows/")
        print("   macOS: brew install postgresql")
        print("   Ubuntu: sudo apt install postgresql postgresql-contrib")
        print("\n   Then start the service:")
        print("   Windows: Start PostgreSQL from Services")
        print("   macOS: brew services start postgresql")
        print("   Ubuntu: sudo systemctl start postgresql")
        return

    # Get superuser credentials
    print("\n🔐 PostgreSQL Superuser Access")
    print("   (Usually 'postgres' user)")
    pg_user = input("Enter PostgreSQL superuser username [postgres]: ").strip() or 'postgres'

    # Note: getpass doesn't work well in some environments, so we'll use input
    print("   ⚠️  Note: You may be prompted for the password")
    print("   If using 'postgres' user, you might need to switch to postgres user:")
    print("   Windows: Run this script as Administrator, or use pgAdmin")
    print("   Linux/macOS: sudo -u postgres ./setup_db.py")

    # Create database
    print("\n📦 Creating database 'tb_detection'...")
    result = run_psql_command(
        "CREATE DATABASE tb_detection;",
        user=pg_user
    )

    if result is None:
        print("❌ Failed to create database. It might already exist, continuing...")
    else:
        print("✅ Database 'tb_detection' created")

    # Create user
    print("\n👤 Creating database user 'tb_user'...")
    user_password = 'tb_password'  # Default password

    # Drop user if exists, then create
    run_psql_command(f"DROP USER IF EXISTS tb_user;", user=pg_user)
    result = run_psql_command(
        f"CREATE USER tb_user WITH PASSWORD '{user_password}';",
        user=pg_user
    )

    if result is None:
        print("❌ Failed to create user")
        return
    else:
        print("✅ User 'tb_user' created")

    # Grant privileges
    print("\n🔑 Granting privileges...")
    result = run_psql_command(
        "GRANT ALL PRIVILEGES ON DATABASE tb_detection TO tb_user;",
        user=pg_user
    )

    if result is None:
        print("❌ Failed to grant privileges")
        return
    else:
        print("✅ Privileges granted")

    # Create .env file
    print("\n📝 Creating environment configuration...")
    env_path = Path(__file__).parent / '.env'
    env_content = f"""# Database Configuration
DATABASE_URL=postgresql://tb_user:{user_password}@localhost:5432/tb_detection

# Flask Configuration
FLASK_ENV=development
SECRET_KEY={os.urandom(24).hex()}

# Optional: Database Connection Pool Settings
SQLALCHEMY_POOL_SIZE=10
SQLALCHEMY_MAX_OVERFLOW=20
"""

    try:
        with open(env_path, 'w') as f:
            f.write(env_content)
        print("✅ Created .env file with database configuration")
    except Exception as e:
        print(f"❌ Failed to create .env file: {e}")
        return

    print("\n🎉 Database setup complete!")
    print("\n📋 Next steps:")
    print("   1. Install Python dependencies: pip install -r requirements.txt")
    print("   2. Initialize database tables: python init_db.py")
    print("   3. Start the server: python app.py")
    print("\n🔧 Configuration saved to .env file")

if __name__ == '__main__':
    setup_database()