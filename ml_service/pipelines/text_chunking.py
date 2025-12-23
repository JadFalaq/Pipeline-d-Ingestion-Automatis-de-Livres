"""
Text chunking utilities for processing large texts.
"""
import re
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)


class TextChunker:
    """Utility class for chunking large texts into manageable pieces."""
    
    def __init__(self, overlap_ratio: float = 0.1):
        """
        Initialize text chunker.
        
        Args:
            overlap_ratio: Ratio of overlap between chunks (0.0 to 0.5)
        """
        self.overlap_ratio = max(0.0, min(0.5, overlap_ratio))
    
    def chunk_text(self, text: str, max_chunk_size: int = 2000, 
                   chunk_by: str = 'sentences') -> List[str]:
        """
        Chunk text into smaller pieces.
        
        Args:
            text: Input text to chunk
            max_chunk_size: Maximum size of each chunk in characters
            chunk_by: Method to chunk by ('sentences', 'paragraphs', 'words')
            
        Returns:
            List of text chunks
        """
        if not text or not text.strip():
            return []
        
        text = text.strip()
        
        # If text is already small enough, return as single chunk
        if len(text) <= max_chunk_size:
            return [text]
        
        if chunk_by == 'sentences':
            return self._chunk_by_sentences(text, max_chunk_size)
        elif chunk_by == 'paragraphs':
            return self._chunk_by_paragraphs(text, max_chunk_size)
        elif chunk_by == 'words':
            return self._chunk_by_words(text, max_chunk_size)
        else:
            raise ValueError(f"Unknown chunking method: {chunk_by}")
    
    def _chunk_by_sentences(self, text: str, max_chunk_size: int) -> List[str]:
        """Chunk text by sentences with overlap."""
        # Split into sentences
        sentences = self._split_sentences(text)
        
        if not sentences:
            return [text]
        
        chunks = []
        current_chunk = []
        current_size = 0
        
        for sentence in sentences:
            sentence_size = len(sentence)
            
            # If adding this sentence would exceed max size, finalize current chunk
            if current_size + sentence_size > max_chunk_size and current_chunk:
                chunk_text = ' '.join(current_chunk)
                chunks.append(chunk_text)
                
                # Calculate overlap
                overlap_size = int(len(current_chunk) * self.overlap_ratio)
                current_chunk = current_chunk[-overlap_size:] if overlap_size > 0 else []
                current_size = sum(len(s) for s in current_chunk)
            
            current_chunk.append(sentence)
            current_size += sentence_size + 1  # +1 for space
        
        # Add final chunk
        if current_chunk:
            chunk_text = ' '.join(current_chunk)
            chunks.append(chunk_text)
        
        return chunks
    
    def _chunk_by_paragraphs(self, text: str, max_chunk_size: int) -> List[str]:
        """Chunk text by paragraphs with overlap."""
        # Split into paragraphs
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        
        if not paragraphs:
            return self._chunk_by_sentences(text, max_chunk_size)
        
        chunks = []
        current_chunk = []
        current_size = 0
        
        for paragraph in paragraphs:
            paragraph_size = len(paragraph)
            
            # If paragraph itself is too large, chunk it by sentences
            if paragraph_size > max_chunk_size:
                # Finalize current chunk if it exists
                if current_chunk:
                    chunk_text = '\n\n'.join(current_chunk)
                    chunks.append(chunk_text)
                    current_chunk = []
                    current_size = 0
                
                # Chunk the large paragraph by sentences
                para_chunks = self._chunk_by_sentences(paragraph, max_chunk_size)
                chunks.extend(para_chunks)
                continue
            
            # If adding this paragraph would exceed max size, finalize current chunk
            if current_size + paragraph_size > max_chunk_size and current_chunk:
                chunk_text = '\n\n'.join(current_chunk)
                chunks.append(chunk_text)
                
                # Calculate overlap
                overlap_size = int(len(current_chunk) * self.overlap_ratio)
                current_chunk = current_chunk[-overlap_size:] if overlap_size > 0 else []
                current_size = sum(len(p) for p in current_chunk) + len(current_chunk) * 2  # +2 for \n\n
            
            current_chunk.append(paragraph)
            current_size += paragraph_size + 2  # +2 for \n\n
        
        # Add final chunk
        if current_chunk:
            chunk_text = '\n\n'.join(current_chunk)
            chunks.append(chunk_text)
        
        return chunks
    
    def _chunk_by_words(self, text: str, max_chunk_size: int) -> List[str]:
        """Chunk text by words with overlap."""
        words = text.split()
        
        if not words:
            return []
        
        chunks = []
        current_chunk = []
        current_size = 0
        
        for word in words:
            word_size = len(word) + 1  # +1 for space
            
            # If adding this word would exceed max size, finalize current chunk
            if current_size + word_size > max_chunk_size and current_chunk:
                chunk_text = ' '.join(current_chunk)
                chunks.append(chunk_text)
                
                # Calculate overlap
                overlap_size = int(len(current_chunk) * self.overlap_ratio)
                current_chunk = current_chunk[-overlap_size:] if overlap_size > 0 else []
                current_size = sum(len(w) + 1 for w in current_chunk)
            
            current_chunk.append(word)
            current_size += word_size
        
        # Add final chunk
        if current_chunk:
            chunk_text = ' '.join(current_chunk)
            chunks.append(chunk_text)
        
        return chunks
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences using regex."""
        # Pattern to split on sentence endings, but preserve abbreviations
        sentence_pattern = r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\!|\?)\s+'
        
        sentences = re.split(sentence_pattern, text)
        
        # Clean up sentences
        cleaned_sentences = []
        for sentence in sentences:
            sentence = sentence.strip()
            if sentence:
                cleaned_sentences.append(sentence)
        
        return cleaned_sentences
    
    def get_chunk_info(self, chunks: List[str]) -> dict:
        """Get information about the chunks."""
        if not chunks:
            return {
                'total_chunks': 0,
                'total_characters': 0,
                'average_chunk_size': 0,
                'min_chunk_size': 0,
                'max_chunk_size': 0
            }
        
        chunk_sizes = [len(chunk) for chunk in chunks]
        
        return {
            'total_chunks': len(chunks),
            'total_characters': sum(chunk_sizes),
            'average_chunk_size': sum(chunk_sizes) / len(chunks),
            'min_chunk_size': min(chunk_sizes),
            'max_chunk_size': max(chunk_sizes)
        }
    
    def merge_small_chunks(self, chunks: List[str], min_chunk_size: int = 100) -> List[str]:
        """Merge chunks that are too small with adjacent chunks."""
        if not chunks:
            return chunks
        
        merged_chunks = []
        current_chunk = chunks[0]
        
        for i in range(1, len(chunks)):
            next_chunk = chunks[i]
            
            # If current chunk is too small, merge with next
            if len(current_chunk) < min_chunk_size:
                current_chunk += ' ' + next_chunk
            else:
                merged_chunks.append(current_chunk)
                current_chunk = next_chunk
        
        # Add the last chunk
        merged_chunks.append(current_chunk)
        
        return merged_chunks
    
    def smart_chunk(self, text: str, max_chunk_size: int = 2000, 
                   min_chunk_size: int = 100) -> List[str]:
        """
        Smart chunking that tries different methods and optimizes results.
        
        Args:
            text: Input text to chunk
            max_chunk_size: Maximum size of each chunk
            min_chunk_size: Minimum size of each chunk
            
        Returns:
            Optimized list of text chunks
        """
        if not text or len(text) <= max_chunk_size:
            return [text] if text else []
        
        # Try different chunking methods and choose the best
        methods = ['paragraphs', 'sentences', 'words']
        best_chunks = None
        best_score = float('inf')
        
        for method in methods:
            try:
                chunks = self.chunk_text(text, max_chunk_size, method)
                
                # Merge small chunks
                chunks = self.merge_small_chunks(chunks, min_chunk_size)
                
                # Score the chunking (prefer fewer chunks with more even sizes)
                chunk_info = self.get_chunk_info(chunks)
                size_variance = sum((size - chunk_info['average_chunk_size']) ** 2 
                                  for size in [len(c) for c in chunks])
                score = len(chunks) + (size_variance / 1000000)  # Normalize variance
                
                if score < best_score:
                    best_score = score
                    best_chunks = chunks
                    
            except Exception as e:
                logger.warning(f"Chunking method {method} failed: {e}")
                continue
        
        return best_chunks or [text]
