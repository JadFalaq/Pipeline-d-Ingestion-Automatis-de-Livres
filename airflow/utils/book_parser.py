"""
Book parsing utilities for PDF and EPUB files.
"""
import os
import logging
from typing import Dict, List, Optional, Union
import PyPDF2
import pdfplumber
import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup
import re

logger = logging.getLogger(__name__)


class BookParser:
    """Parser for PDF and EPUB books."""
    
    def __init__(self):
        self.supported_formats = ['.pdf', '.epub']
    
    def parse_book(self, file_path: str) -> Dict:
        """
        Parse a book file and extract structured content.
        
        Args:
            file_path: Path to the book file
            
        Returns:
            Dictionary containing book metadata and structured content
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Book file not found: {file_path}")
        
        file_ext = os.path.splitext(file_path)[1].lower()
        book_id = os.path.splitext(os.path.basename(file_path))[0]
        
        if file_ext == '.pdf':
            return self._parse_pdf(file_path, book_id)
        elif file_ext == '.epub':
            return self._parse_epub(file_path, book_id)
        else:
            raise ValueError(f"Unsupported file format: {file_ext}")
    
    def _parse_pdf(self, file_path: str, book_id: str) -> Dict:
        """Parse PDF file and extract content."""
        try:
            # Try with pdfplumber first (better text extraction)
            return self._parse_pdf_with_pdfplumber(file_path, book_id)
        except Exception as e:
            logger.warning(f"pdfplumber failed for {file_path}: {e}")
            try:
                # Fallback to PyPDF2
                return self._parse_pdf_with_pypdf2(file_path, book_id)
            except Exception as e2:
                logger.error(f"Both PDF parsers failed for {file_path}: {e2}")
                # Create segments as fallback
                return self._create_fallback_segments(file_path, book_id, "PDF parsing failed")
    
    def _parse_pdf_with_pdfplumber(self, file_path: str, book_id: str) -> Dict:
        """Parse PDF using pdfplumber."""
        chapters = []
        full_text = ""
        
        with pdfplumber.open(file_path) as pdf:
            current_chapter = None
            chapter_text = ""
            
            for page_num, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                full_text += text + "\n"
                
                # Simple chapter detection based on common patterns
                lines = text.split('\n')
                for line in lines:
                    line = line.strip()
                    if self._is_chapter_heading(line):
                        # Save previous chapter
                        if current_chapter and chapter_text.strip():
                            chapters.append({
                                "title": current_chapter,
                                "content": chapter_text.strip(),
                                "page_start": chapters[-1]["page_end"] + 1 if chapters else 1,
                                "page_end": page_num
                            })
                        
                        # Start new chapter
                        current_chapter = line
                        chapter_text = ""
                    else:
                        chapter_text += line + "\n"
            
            # Add final chapter
            if current_chapter and chapter_text.strip():
                chapters.append({
                    "title": current_chapter,
                    "content": chapter_text.strip(),
                    "page_start": chapters[-1]["page_end"] + 1 if chapters else 1,
                    "page_end": len(pdf.pages)
                })
        
        # If no chapters found, create segments
        if not chapters:
            chapters = self._create_text_segments(full_text, book_id)
        
        return {
            "book_id": book_id,
            "title": self._extract_title_from_text(full_text) or book_id,
            "format": "pdf",
            "total_pages": len(pdf.pages) if 'pdf' in locals() else 0,
            "chapters": chapters,
            "full_text": full_text,
            "parsing_method": "pdfplumber"
        }
    
    def _parse_pdf_with_pypdf2(self, file_path: str, book_id: str) -> Dict:
        """Parse PDF using PyPDF2 as fallback."""
        chapters = []
        full_text = ""
        
        with open(file_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            
            for page_num, page in enumerate(pdf_reader.pages):
                text = page.extract_text()
                full_text += text + "\n"
        
        # Create segments since PyPDF2 has limited structure detection
        chapters = self._create_text_segments(full_text, book_id)
        
        return {
            "book_id": book_id,
            "title": self._extract_title_from_text(full_text) or book_id,
            "format": "pdf",
            "total_pages": len(pdf_reader.pages),
            "chapters": chapters,
            "full_text": full_text,
            "parsing_method": "pypdf2"
        }
    
    def _parse_epub(self, file_path: str, book_id: str) -> Dict:
        """Parse EPUB file and extract content."""
        try:
            book = epub.read_epub(file_path)
            chapters = []
            full_text = ""
            
            # Get book metadata
            title = book.get_metadata('DC', 'title')
            title = title[0][0] if title else book_id
            
            # Extract chapters from spine
            for item_id, linear in book.spine:
                item = book.get_item_by_id(item_id)
                if item.get_type() == ebooklib.ITEM_DOCUMENT:
                    content = item.get_content().decode('utf-8')
                    soup = BeautifulSoup(content, 'html.parser')
                    
                    # Extract text
                    text = soup.get_text()
                    full_text += text + "\n"
                    
                    # Try to get chapter title
                    chapter_title = self._extract_chapter_title_from_html(soup) or f"Chapter {len(chapters) + 1}"
                    
                    if text.strip():
                        chapters.append({
                            "title": chapter_title,
                            "content": text.strip(),
                            "item_id": item_id,
                            "chapter_number": len(chapters) + 1
                        })
            
            # If no chapters found, create segments
            if not chapters:
                chapters = self._create_text_segments(full_text, book_id)
            
            return {
                "book_id": book_id,
                "title": title,
                "format": "epub",
                "chapters": chapters,
                "full_text": full_text,
                "parsing_method": "ebooklib"
            }
            
        except Exception as e:
            logger.error(f"EPUB parsing failed for {file_path}: {e}")
            return self._create_fallback_segments(file_path, book_id, "EPUB parsing failed")
    
    def _is_chapter_heading(self, line: str) -> bool:
        """Detect if a line is likely a chapter heading."""
        line = line.strip()
        if not line:
            return False
        
        # Common chapter patterns
        patterns = [
            r'^chapter\s+\d+',
            r'^ch\.\s*\d+',
            r'^\d+\.\s+',
            r'^part\s+\d+',
            r'^section\s+\d+',
        ]
        
        for pattern in patterns:
            if re.match(pattern, line.lower()):
                return True
        
        # Check if line is short, uppercase, and likely a heading
        if len(line) < 100 and line.isupper() and len(line.split()) <= 10:
            return True
        
        return False
    
    def _extract_chapter_title_from_html(self, soup: BeautifulSoup) -> Optional[str]:
        """Extract chapter title from HTML content."""
        # Try different heading tags
        for tag in ['h1', 'h2', 'h3', 'title']:
            element = soup.find(tag)
            if element and element.get_text().strip():
                return element.get_text().strip()
        
        return None
    
    def _extract_title_from_text(self, text: str) -> Optional[str]:
        """Extract book title from text content."""
        lines = text.split('\n')[:20]  # Check first 20 lines
        for line in lines:
            line = line.strip()
            if line and len(line) < 200 and not line.lower().startswith('chapter'):
                return line
        return None
    
    def _create_text_segments(self, text: str, book_id: str, segment_size: int = 3000) -> List[Dict]:
        """Create text segments when no chapters are detected."""
        segments = []
        words = text.split()
        
        current_segment = []
        current_length = 0
        
        for word in words:
            current_segment.append(word)
            current_length += len(word) + 1
            
            if current_length >= segment_size:
                segment_text = ' '.join(current_segment)
                segments.append({
                    "title": f"Segment {len(segments) + 1}",
                    "content": segment_text,
                    "segment_number": len(segments) + 1,
                    "word_count": len(current_segment)
                })
                current_segment = []
                current_length = 0
        
        # Add remaining words as final segment
        if current_segment:
            segment_text = ' '.join(current_segment)
            segments.append({
                "title": f"Segment {len(segments) + 1}",
                "content": segment_text,
                "segment_number": len(segments) + 1,
                "word_count": len(current_segment)
            })
        
        return segments
    
    def _create_fallback_segments(self, file_path: str, book_id: str, error_msg: str) -> Dict:
        """Create fallback structure when parsing fails."""
        return {
            "book_id": book_id,
            "title": book_id,
            "format": os.path.splitext(file_path)[1].lower().replace('.', ''),
            "chapters": [{
                "title": "Parsing Failed",
                "content": f"Failed to parse book: {error_msg}",
                "segment_number": 1
            }],
            "full_text": f"Parsing failed for {file_path}: {error_msg}",
            "parsing_method": "fallback",
            "error": error_msg
        }


def discover_books(books_dir: str) -> List[Dict]:
    """
    Discover book files in the specified directory.
    
    Args:
        books_dir: Directory containing book files
        
    Returns:
        List of book information dictionaries
    """
    books = []
    parser = BookParser()
    
    if not os.path.exists(books_dir):
        logger.warning(f"Books directory not found: {books_dir}")
        return books
    
    for filename in os.listdir(books_dir):
        file_path = os.path.join(books_dir, filename)
        if os.path.isfile(file_path):
            file_ext = os.path.splitext(filename)[1].lower()
            if file_ext in parser.supported_formats:
                book_id = os.path.splitext(filename)[0]
                books.append({
                    "book_id": book_id,
                    "filename": filename,
                    "path": file_path,
                    "format": file_ext.replace('.', ''),
                    "size": os.path.getsize(file_path)
                })
    
    logger.info(f"Discovered {len(books)} books in {books_dir}")
    return books
