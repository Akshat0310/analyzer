import re
from typing import Dict, List, Optional
from thefuzz import fuzz
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

class HindiEnglishNormalizer:
    """
    Fixed to avoid false positives like "भी" (bhi) matching "soil".
    Enhanced Hindi stopword filtering + stricter matching.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        self.concept_mappings = {
            'water': {
                'variants': ['pani', 'water', 'jal', 'panee', 'panne', 'paani',
                             'irrigation', 'canal', 'nadi', 'tube_well'],
                'concept': 'WATER_SUPPLY',
                'hindi': ['पानी', 'जल', 'सिंचाई', 'नहर', 'ट्यूबवेल'],
                'category': 'Resource',
                'min_similarity': 85  # Stricter threshold
            },
            'fertilizer': {
                'variants': ['khad', 'fertilizer', 'khed_khad', 'manure', 'urea',
                             'npo', 'dap', 'compost', 'khadd'],
                'concept': 'FERTILIZER',
                'hindi': ['खाद', 'पोषक_तत्व', 'खाद_पोषक', 'गोबर'],
                'category': 'Input',
                'min_similarity': 85
            },
            'seeds': {
                'variants': ['bij', 'seed', 'beej', 'seed_quality', 'variety', 'hybrid', 'beej'],
                'concept': 'SEEDS',
                'hindi': ['बीज', 'बीज_गुणवत्ता', 'किस्म'],
                'category': 'Input',
                'min_similarity': 85
            },
            'soil': {
                'variants': ['mitti', 'soil', 'soil_quality', 'black_soil', 'mitti_quality'],
                'concept': 'SOIL_QUALITY',
                'hindi': ['मिट्टी', 'भूमि', 'मिट्टी_गुणवत्ता', 'काली_मिट्टी'],
                'category': 'Resource',
                'min_similarity': 88  # Even stricter for soil (avoids "bhi")
            },
            'crop': {
                'variants': ['fasal', 'crop', 'upj', 'crop_type', 'produce', 'cereals', 'pulses'],
                'concept': 'CROP_TYPE',
                'hindi': ['फसल', 'उपज', 'फसल_प्रकार', 'अनाज', 'दाल'],
                'category': 'Output',
                'min_similarity': 85
            },
            'rain': {
                'variants': ['barish', 'rain', 'varsha', 'rainfall', 'monsoon', 'weather'],
                'concept': 'RAINFALL',
                'hindi': ['बारिश', 'वर्षा', 'मौसम', 'बरसात'],
                'category': 'Weather',
                'min_similarity': 85
            }
        }
        self.devanagari_mapping = {
            'अ': 'a', 'आ': 'aa', 'इ': 'i', 'ई': 'ii', 'उ': 'u', 'ऊ': 'uu',
            'ए': 'e', 'ऐ': 'ai', 'ओ': 'o', 'औ': 'au', 'ा': 'aa', 'ि': 'i',
            'ी': 'ii', 'ु': 'u', 'ू': 'uu', 'े': 'e', 'ै': 'ai', 'ो': 'o',
            'ौ': 'au', 'क': 'k', 'ख': 'kh', 'ग': 'g', 'घ': 'gh', 'च': 'ch',
            'छ': 'chh', 'ज': 'j', 'झ': 'jh', 'ट': 't', 'ठ': 'th', 'ड': 'd',
            'ढ': 'dh', 'त': 't', 'थ': 'th', 'द': 'd', 'ध': 'dh', 'न': 'n',
            'प': 'p', 'फ': 'ph', 'ब': 'b', 'भ': 'bh', 'म': 'm', 'य': 'y',
            'र': 'r', 'ल': 'l', 'व': 'v', 'श': 'sh', 'स': 's', 'ह': 'h'
        }

        
        self.hindi_stopwords = {
            'है', 'हैं', 'का', 'के', 'की', 'को', 'में', 'से', 'या', 'और',
            'यह', 'वह', 'वो', 'हम', 'आप', 'तुम', 'मुझे', 'उन्हें', 'इसे',
            'भी', 'ही', 'तो', 'था', 'थी', 'थे', 'हो', 'हुए', 'कर', 'करने',
            'नहीं', 'ना', 'बहुत', 'अच्छा', 'अच्छी', 'अच्छे', 'बहुत', 'कुछ'
        }
        
        self.english_stopwords = {
            'is', 'are', 'was', 'were', 'be', 'been', 'being',
            'a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at',
            'to', 'for', 'with', 'by', 'from', 'as', 'of'
        }
        
        # Hindi → English translation model (for Devanagari only)
        self.translation_model_name = "Helsinki-NLP/opus-mt-hi-en"
        self._translator_tokenizer = AutoTokenizer.from_pretrained(self.translation_model_name)
        self._translator_model = AutoModelForSeq2SeqLM.from_pretrained(self.translation_model_name)
        self._translator_model.eval()
    
    def is_romanized_hindi(self, text: str) -> bool:
        """Detect Romanized Hindi (Hinglish)."""
        if re.search(r'[\u0900-\u097F]', text):
            return False
        
        tokens = re.findall(r'\b\w+\b', text.lower())
        if len(tokens) == 0:
            return False
        
        hinglish_patterns = ['ka', 'ki', 'ke', 'me', 'se', 'hai', 'h', 'gaya', 'gayi', 'achha', 'acha', 'bhi']
        pattern_count = sum(1 for token in tokens if token in hinglish_patterns)
        
        vowel_count = sum(sum(1 for c in token if c in 'aeiou') for token in tokens)
        avg_vowels = vowel_count / len(tokens) if tokens else 0
        
        is_short_words = all(len(token) <= 6 for token in tokens)
        has_hinglish = pattern_count >= 1
        
        return is_short_words and avg_vowels <= 1.2 and has_hinglish
    
    def transliterate_devanagari(self, text: str) -> str:
        result = text
        for hindi_char in sorted(self.devanagari_mapping, key=len, reverse=True):
            latin_char = self.devanagari_mapping[hindi_char]
            result = result.replace(hindi_char, latin_char)
        return result
    
    def translate_hi_to_en(self, text: str) -> str:
        if not text or text.isspace():
            return ""
        text = text.strip()
        if len(text) > 300:
            text = text[:300]
        inputs = self._translator_tokenizer(text, return_tensors="pt", truncation=True)
        with torch.no_grad():
            outputs = self._translator_model.generate(**inputs, max_new_tokens=80)
        translated = self._translator_tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
        return translated.strip()
    
    def detect_script(self, text: str) -> str:
        devanagari_count = len(re.findall(r'[\u0900-\u097F]', text))
        latin_count = len(re.findall(r'[a-zA-Z]', text))
        
        if devanagari_count > 0 and latin_count > 0:
            return 'mixed'
        elif devanagari_count > latin_count:
            return 'hindi'
        elif self.is_romanized_hindi(text):
            return 'romanized_hindi'
        return 'english'
    
    def remove_punctuation(self, text: str) -> str:
        text = re.sub(r'[.,!?;:—\-\'"“”'']', ' ', text)
        return text
    
    def normalize_whitespace(self, text: str) -> str:
        return ' '.join(text.split())
    
    def fuzzy_match_concept(self, token: str) -> Optional[Dict]:
        """Enhanced matching with per-concept thresholds and stopword filtering."""
        token_lower = token.lower()
        
        # ✅ Skip common Hindi words that cause false positives
        common_noise = ['bhi', 'भी', 'hi', 'hee', 'toh', 'kar', 'na', 'nahi']
        if token_lower in common_noise:
            return None
        
        best_match = None
        best_score = 0
        
        for concept_key, mapping in self.concept_mappings.items():
            all_variants = mapping['variants'] + mapping['hindi']
            
            for variant in all_variants:
                # ✅ Use partial ratio for better agricultural term matching
                similarity = fuzz.partial_ratio(token_lower, variant.lower())
                
                # ✅ Per-concept minimum similarity threshold
                min_sim = mapping.get('min_similarity', 85)
                
                if similarity > best_score and similarity >= min_sim:
                    best_score = similarity
                    best_match = {
                        'concept': mapping['concept'],
                        'category': mapping['category'],
                        'confidence': int(similarity),
                        'matched_variant': variant,
                        'weight': mapping.get('weight', 1.0)
                    }
        
        return best_match
    
    def tokenize(self, text: str) -> List[str]:
        tokens = re.findall(r'\b[\w]+\b', text.lower())
        return [t for t in tokens if len(t) > 2]  # Ignore 1-2 letter tokens
    
    def is_stopword(self, token: str) -> bool:
        token_lower = token.lower()
        return (token_lower in self.english_stopwords or 
                token_lower in self.hindi_stopwords or
                len(token_lower) <= 2)  # Short words are likely stopwords
    
    def normalize(self, text: str) -> Dict:
        result = {
            'original_text': text,
            'script_detected': None,
            'normalized_text': None,
            'tokens': [],
            'concepts': [],
            'statistics': {},
            'full_english_translation': None,
            'success': False,
            'error': None
        }
        
        try:
            script = self.detect_script(text)
            result['script_detected'] = script
            
            # Internal processing
            if script in ['hindi', 'mixed']:
                processed = self.transliterate_devanagari(text)
            else:
                processed = text
            
            processed = self.remove_punctuation(processed)
            processed = self.normalize_whitespace(processed)
            result['normalized_text'] = processed
            
            tokens = self.tokenize(processed)
            
            concept_matches = []
            token_results = []
            
            for token in tokens:
                is_stop = self.is_stopword(token)
                match = self.fuzzy_match_concept(token)
                
                english_translation = None
                if match:
                    english_translation = match['concept'].replace('_', ' ').title()
                
                token_results.append({
                    'token': token,
                    'is_stopword': is_stop,
                    'match': match,
                    'english_translation': english_translation
                })
                
                if match and not is_stop:
                    concept_matches.append(match)
            
            result['tokens'] = token_results
            result['concepts'] = concept_matches
            
            # Statistics
            stats = {
                'total_tokens': len(tokens),
                'stopwords_removed': sum(1 for t in token_results if t['is_stopword']),
                'concepts_found': len(concept_matches),
                'average_confidence': round(
                    sum(m['confidence'] for m in concept_matches) / len(concept_matches) 
                    if concept_matches else 0, 2
                ),
                'unique_concepts': len(set(m['concept'] for m in concept_matches))
            }
            result['statistics'] = stats
            result['success'] = True
        
        except Exception as e:
            result['success'] = False
            result['error'] = str(e)
        
        return result
