"""
Data loader for Enron Email Corpus processing
"""
import os
import json
import random
from typing import Dict, List, Tuple
from pathlib import Path
import logging
import nltk
from nltk.tokenize import sent_tokenize
from tqdm import tqdm

logger = logging.getLogger(__name__)

class EnronDataLoader:
    def __init__(self, data_dir: str = "data/enron"):
        self.data_dir = Path(data_dir)
        self.cache_dir = self.data_dir / "cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Download required NLTK data
        nltk.download('punkt')
        
    def download_corpus(self):
        """Download Enron Email Corpus if not already present"""
        if not (self.data_dir / "raw").exists():
            logger.info("Downloading Enron Email Corpus...")
            # TODO: Implement actual download logic
            pass
    
    def preprocess_emails(self) -> List[str]:
        """
        Preprocess emails and extract sentences
        
        Returns:
            List[str]: List of preprocessed sentences
        """
        cache_file = self.cache_dir / "preprocessed_sentences.json"
        
        if cache_file.exists():
            logger.info("Loading preprocessed sentences from cache...")
            with open(cache_file, 'r') as f:
                return json.load(f)
        
        logger.info("Preprocessing emails...")
        sentences = []
        
        # Process each email file
        for email_file in tqdm(list(self.data_dir.glob("**/*.txt"))):
            with open(email_file, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
                
                # Extract email body (simple approach)
                if "\n\n" in content:
                    body = content.split("\n\n", 1)[1]
                else:
                    body = content
                
                # Split into sentences
                email_sentences = sent_tokenize(body)
                
                # Basic filtering
                filtered_sentences = [
                    s.strip() for s in email_sentences
                    if (len(s.split()) >= 3 and  # At least 3 words
                        len(s.split()) <= 30 and  # Not too long
                        not any(char.isdigit() for char in s) and  # No numbers
                        s.isprintable() and  # Only printable characters
                        not s.startswith('>'))  # Not quoted text
                ]
                
                sentences.extend(filtered_sentences)
        
        # Save to cache
        with open(cache_file, 'w') as f:
            json.dump(sentences, f)
        
        return sentences
    
    def categorize_by_domain(self, sentences: List[str]) -> Dict[str, List[str]]:
        """
        Categorize sentences by domain
        
        Args:
            sentences: List of sentences to categorize
            
        Returns:
            Dict[str, List[str]]: Sentences categorized by domain
        """
        # Simple keyword-based categorization
        domain_keywords = {
            'business': ['meeting', 'contract', 'deal', 'market', 'price', 'business'],
            'technical': ['system', 'data', 'server', 'network', 'software', 'technical'],
            'casual': ['lunch', 'weekend', 'family', 'friend', 'holiday', 'dinner']
        }
        
        categorized = {domain: [] for domain in domain_keywords}
        
        for sentence in sentences:
            words = set(sentence.lower().split())
            
            # Check each domain
            for domain, keywords in domain_keywords.items():
                if any(keyword in words for keyword in keywords):
                    categorized[domain].append(sentence)
                    break
        
        return categorized
    
    def load_test_sentences(self, num_sentences: int = 1000) -> List[str]:
        """
        Load test sentences
        
        Args:
            num_sentences: Number of test sentences to load
            
        Returns:
            List[str]: Test sentences
        """
        cache_file = self.cache_dir / "test_sentences.json"
        
        if cache_file.exists():
            with open(cache_file, 'r') as f:
                return json.load(f)
        
        # Get all sentences
        all_sentences = self.preprocess_emails()
        
        # Randomly select test sentences
        test_sentences = random.sample(all_sentences, num_sentences)
        
        # Save to cache
        with open(cache_file, 'w') as f:
            json.dump(test_sentences, f)
        
        return test_sentences
    
    def load_domain_specific_sentences(self, sentences_per_domain: int = 300) -> Dict[str, List[str]]:
        """
        Load domain-specific test sentences
        
        Args:
            sentences_per_domain: Number of sentences per domain
            
        Returns:
            Dict[str, List[str]]: Test sentences by domain
        """
        cache_file = self.cache_dir / "domain_sentences.json"
        
        if cache_file.exists():
            with open(cache_file, 'r') as f:
                return json.load(f)
        
        # Get all sentences
        all_sentences = self.preprocess_emails()
        
        # Categorize sentences
        categorized = self.categorize_by_domain(all_sentences)
        
        # Sample sentences from each domain
        domain_sentences = {}
        for domain, sentences in categorized.items():
            if len(sentences) >= sentences_per_domain:
                domain_sentences[domain] = random.sample(sentences, sentences_per_domain)
            else:
                domain_sentences[domain] = sentences
        
        # Save to cache
        with open(cache_file, 'w') as f:
            json.dump(domain_sentences, f)
        
        return domain_sentences 