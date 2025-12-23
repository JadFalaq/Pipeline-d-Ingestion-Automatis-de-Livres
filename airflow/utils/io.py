"""
I/O utilities for file operations and data persistence.
"""
import os
import json
import logging
from datetime import datetime
from typing import Dict, Any, List, Optional
import shutil

logger = logging.getLogger(__name__)


class IOManager:
    """Manages file I/O operations for the book processing pipeline."""
    
    def __init__(self, base_output_dir: str = "/opt/airflow/data/outputs"):
        self.base_output_dir = base_output_dir
        self.ensure_directory(base_output_dir)
    
    def ensure_directory(self, directory: str) -> None:
        """Ensure directory exists, create if it doesn't."""
        os.makedirs(directory, exist_ok=True)
    
    def get_book_output_dir(self, book_id: str, run_timestamp: str = None) -> str:
        """Get the output directory for a specific book and run."""
        if run_timestamp is None:
            run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        book_dir = os.path.join(self.base_output_dir, book_id, run_timestamp)
        self.ensure_directory(book_dir)
        return book_dir
    
    def save_json(self, data: Dict[str, Any], file_path: str) -> str:
        """
        Save data as JSON file.
        
        Args:
            data: Data to save
            file_path: Full path to save the file
            
        Returns:
            Path to the saved file
        """
        try:
            # Ensure directory exists
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Saved JSON data to {file_path}")
            return file_path
        except Exception as e:
            logger.error(f"Failed to save JSON to {file_path}: {e}")
            raise
    
    def load_json(self, file_path: str) -> Dict[str, Any]:
        """
        Load data from JSON file.
        
        Args:
            file_path: Path to the JSON file
            
        Returns:
            Loaded data
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            logger.info(f"Loaded JSON data from {file_path}")
            return data
        except Exception as e:
            logger.error(f"Failed to load JSON from {file_path}: {e}")
            raise
    
    def save_text(self, text: str, file_path: str) -> str:
        """
        Save text to file.
        
        Args:
            text: Text content to save
            file_path: Full path to save the file
            
        Returns:
            Path to the saved file
        """
        try:
            # Ensure directory exists
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(text)
            
            logger.info(f"Saved text to {file_path}")
            return file_path
        except Exception as e:
            logger.error(f"Failed to save text to {file_path}: {e}")
            raise
    
    def load_text(self, file_path: str) -> str:
        """
        Load text from file.
        
        Args:
            file_path: Path to the text file
            
        Returns:
            Text content
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            
            logger.info(f"Loaded text from {file_path}")
            return text
        except Exception as e:
            logger.error(f"Failed to load text from {file_path}: {e}")
            raise
    
    def save_binary(self, data: bytes, file_path: str) -> str:
        """
        Save binary data to file.
        
        Args:
            data: Binary data to save
            file_path: Full path to save the file
            
        Returns:
            Path to the saved file
        """
        try:
            # Ensure directory exists
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            
            with open(file_path, 'wb') as f:
                f.write(data)
            
            logger.info(f"Saved binary data to {file_path}")
            return file_path
        except Exception as e:
            logger.error(f"Failed to save binary data to {file_path}: {e}")
            raise
    
    def file_exists(self, file_path: str) -> bool:
        """Check if file exists."""
        return os.path.exists(file_path)
    
    def get_file_size(self, file_path: str) -> int:
        """Get file size in bytes."""
        return os.path.getsize(file_path) if self.file_exists(file_path) else 0
    
    def copy_file(self, source: str, destination: str) -> str:
        """
        Copy file from source to destination.
        
        Args:
            source: Source file path
            destination: Destination file path
            
        Returns:
            Destination file path
        """
        try:
            # Ensure destination directory exists
            os.makedirs(os.path.dirname(destination), exist_ok=True)
            
            shutil.copy2(source, destination)
            logger.info(f"Copied file from {source} to {destination}")
            return destination
        except Exception as e:
            logger.error(f"Failed to copy file from {source} to {destination}: {e}")
            raise
    
    def list_files(self, directory: str, extension: str = None) -> List[str]:
        """
        List files in directory, optionally filtered by extension.
        
        Args:
            directory: Directory to list files from
            extension: Optional file extension filter (e.g., '.json')
            
        Returns:
            List of file paths
        """
        try:
            if not os.path.exists(directory):
                return []
            
            files = []
            for filename in os.listdir(directory):
                file_path = os.path.join(directory, filename)
                if os.path.isfile(file_path):
                    if extension is None or filename.lower().endswith(extension.lower()):
                        files.append(file_path)
            
            return sorted(files)
        except Exception as e:
            logger.error(f"Failed to list files in {directory}: {e}")
            return []
    
    def create_run_metadata(self, book_id: str, run_timestamp: str, metadata: Dict[str, Any]) -> str:
        """
        Create metadata file for a processing run.
        
        Args:
            book_id: Book identifier
            run_timestamp: Run timestamp
            metadata: Metadata to save
            
        Returns:
            Path to metadata file
        """
        output_dir = self.get_book_output_dir(book_id, run_timestamp)
        metadata_path = os.path.join(output_dir, "run_metadata.json")
        
        run_metadata = {
            "book_id": book_id,
            "run_timestamp": run_timestamp,
            "created_at": datetime.now().isoformat(),
            "pipeline_version": "1.0.0",
            **metadata
        }
        
        return self.save_json(run_metadata, metadata_path)
    
    def get_output_file_path(self, book_id: str, run_timestamp: str, filename: str) -> str:
        """
        Get the full path for an output file.
        
        Args:
            book_id: Book identifier
            run_timestamp: Run timestamp
            filename: Output filename
            
        Returns:
            Full file path
        """
        output_dir = self.get_book_output_dir(book_id, run_timestamp)
        return os.path.join(output_dir, filename)
    
    def validate_output_structure(self, book_id: str, run_timestamp: str) -> Dict[str, bool]:
        """
        Validate that all expected output files exist.
        
        Args:
            book_id: Book identifier
            run_timestamp: Run timestamp
            
        Returns:
            Dictionary mapping filename to existence status
        """
        expected_files = [
            "book.json",
            "chapter_summaries.json",
            "summary_2pages.txt",
            "summary_1para.txt",
            "qa.json",
            "translations.json",
            "tts_summary_fr.wav",
            "run_metadata.json"
        ]
        
        output_dir = self.get_book_output_dir(book_id, run_timestamp)
        validation_results = {}
        
        for filename in expected_files:
            file_path = os.path.join(output_dir, filename)
            validation_results[filename] = self.file_exists(file_path)
        
        return validation_results
    
    def cleanup_failed_run(self, book_id: str, run_timestamp: str) -> None:
        """
        Clean up files from a failed run.
        
        Args:
            book_id: Book identifier
            run_timestamp: Run timestamp
        """
        try:
            output_dir = self.get_book_output_dir(book_id, run_timestamp)
            if os.path.exists(output_dir):
                shutil.rmtree(output_dir)
                logger.info(f"Cleaned up failed run directory: {output_dir}")
        except Exception as e:
            logger.error(f"Failed to cleanup run directory: {e}")


def get_run_timestamp() -> str:
    """Generate a run timestamp string."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def create_xcom_reference(file_path: str, data_type: str = "file") -> Dict[str, str]:
    """
    Create an XCom reference to avoid storing large data in XCom.
    
    Args:
        file_path: Path to the file containing the data
        data_type: Type of data (file, json, text, etc.)
        
    Returns:
        XCom reference dictionary
    """
    return {
        "type": "file_reference",
        "data_type": data_type,
        "file_path": file_path,
        "created_at": datetime.now().isoformat()
    }


def resolve_xcom_reference(xcom_data: Dict[str, str], io_manager: IOManager) -> Any:
    """
    Resolve an XCom reference to actual data.
    
    Args:
        xcom_data: XCom reference dictionary
        io_manager: IOManager instance
        
    Returns:
        Resolved data
    """
    if not isinstance(xcom_data, dict) or xcom_data.get("type") != "file_reference":
        return xcom_data
    
    file_path = xcom_data["file_path"]
    data_type = xcom_data.get("data_type", "file")
    
    if data_type == "json":
        return io_manager.load_json(file_path)
    elif data_type == "text":
        return io_manager.load_text(file_path)
    else:
        return file_path
