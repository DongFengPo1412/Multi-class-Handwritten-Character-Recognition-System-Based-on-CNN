import os
import numpy as np
import torch
import sys

# Dictionary of characters in EMNIST ByClass (62 classes)
label_map = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
char_to_idx = {char: i for i, char in enumerate(label_map)}

# Confusing pairs (all lowercase for case-insensitive comparisons)
CONFUSING_PAIRS = [
    ('l', 'i'), ('l', '1'), ('i', '1'),
    ('o', '0'), ('o', 'o'),  # symmetric check
    ('z', '2'),
    ('s', '5'),
    ('g', '9'), ('q', '9'), ('g', 'q'),
    ('u', 'v'), ('v', 'w'), ('u', 'w'),
    ('c', 'o'), ('c', 'e')
]

CONFUSING_SET = set()
for a, b in CONFUSING_PAIRS:
    CONFUSING_SET.add((a.lower(), b.lower()))
    CONFUSING_SET.add((b.lower(), a.lower()))

DIGIT_TO_ALPHA_CONFUSIONS = {
    '0': 'oO',
    '1': 'liLI',
    '2': 'zZ',
    '5': 'sS',
    '6': 'gG',
    '8': 'bB',
    '9': 'gqGQ',
}

class HandwrittenCorrector:
    def __init__(self, dict_path=None):
        self.dictionary = set()
        self.words_by_len = {}
        
        if dict_path is None:
            # Default path in project
            dict_path = os.path.join(os.path.dirname(__file__), "words.txt")
            
        if os.path.exists(dict_path):
            try:
                with open(dict_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        word = line.strip().lower()
                        if word and len(word) >= 2 and word.isalpha():
                            self.dictionary.add(word)
                            l = len(word)
                            if l not in self.words_by_len:
                                self.words_by_len[l] = []
                            self.words_by_len[l].append(word)
                print(f"Corrector: Loaded dictionary with {len(self.dictionary)} words.")
            except Exception as e:
                print(f"Corrector Warning: Failed to load dictionary: {e}")
        else:
            print(f"Corrector Warning: Dictionary file not found at {dict_path}")

    def get_context(self, raw_preds):
        """
        Determine context: 'alpha' (letters), 'numeric' (digits), or 'neutral'.
        """
        # Exclude easily confused characters to avoid feedback loop
        clear_digits = set("34678")
        clear_letters = set("abcdefghjkmnpqrtuvwxyABCDEFGHJKMNPQRSTUVWXY")
        
        digit_count = 0
        letter_count = 0
        for char in raw_preds:
            if char in clear_digits:
                digit_count += 1
            elif char in clear_letters:
                letter_count += 1
                
        if letter_count > digit_count:
            return "alpha"
        elif digit_count > letter_count:
            return "numeric"
        return "neutral"

    def apply_geometry_corrections(self, char_probs, aspect_ratios, relative_heights, context):
        """
        Apply aspect ratio and relative height constraints directly to modify the probability distribution.
        This modifies the probabilities *before* decoding to align vision with geometry.
        """
        n = len(char_probs)
        adjusted_probs = []
        
        for i in range(n):
            prob = char_probs[i].clone()
            ar = aspect_ratios[i]
            rh = relative_heights[i]
            
            # 1. Aspect Ratio for 0 vs O/o
            # 0 is typically narrow, O/o is wide.
            # If w/h is very small (< 0.52), it's highly likely to be 0 (zero) or 1.
            # We penalize 'O' and 'o' if the character is very narrow.
            if ar < 0.52:
                prob[char_to_idx['O']] *= 0.05
                prob[char_to_idx['o']] *= 0.05
                # Give a small boost to '0' and '1'
                prob[char_to_idx['0']] *= 1.5
                prob[char_to_idx['1']] *= 1.5
            else:
                # If wide, penalize '0' and '1'
                prob[char_to_idx['0']] *= 0.05
                prob[char_to_idx['1']] *= 0.05
                
            # 2. Relative Height Casing Correction
            # Case-ambiguous characters: C/c, O/o, S/s, U/u, V/v, W/w, X/x, Z/z
            case_ambiguous = [
                ('C', 'c'), ('O', 'o'), ('S', 's'), ('U', 'u'),
                ('V', 'v'), ('W', 'w'), ('X', 'x'), ('Z', 'z')
            ]
            
            # If relative height is low (< 0.78), it's likely lowercase.
            # If relative height is high (>= 0.78), it's likely uppercase.
            is_lowercase_height = rh < 0.78
            
            for upper_c, lower_c in case_ambiguous:
                u_idx = char_to_idx[upper_c]
                l_idx = char_to_idx[lower_c]
                if is_lowercase_height:
                    # Penalize uppercase, boost lowercase
                    prob[u_idx] *= 0.05
                    prob[l_idx] *= 1.8
                else:
                    # Penalize lowercase, boost uppercase
                    prob[l_idx] *= 0.05
                    prob[u_idx] *= 1.8
                    
            # 3. Contextual biasing
            if context == "alpha":
                # Boost letters, penalize digits
                for digit in "0123456789":
                    prob[char_to_idx[digit]] *= 0.1
            elif context == "numeric":
                # Boost digits, penalize letters
                for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz":
                    prob[char_to_idx[letter]] *= 0.05
                    
            # Normalize back to probability distribution
            prob = prob / (prob.sum() + 1e-9)
            adjusted_probs.append(prob)
            
        return adjusted_probs

    def joint_probability_decode(self, adjusted_probs, raw_str=None):
        """
        Perform Joint Probability Lexicon Decoding.
        Finds the word in the dictionary of length N that maximizes:
        Score(W) = sum( log( P(c_i | x_i) ) )
        We aggregate case probabilities: P_case_insensitive(c) = P(c.lower()) + P(c.upper())
        """
        N = len(adjusted_probs)
        if N < 2 or len(self.dictionary) == 0:
            # If too short or dictionary is empty, just do argmax for each character
            decoded = []
            for prob in adjusted_probs:
                idx = torch.argmax(prob).item()
                decoded.append(label_map[idx])
            return "".join(decoded), 1.0
            
        # Get candidate words of length N, or length N-1 / N+1
        candidates = self.words_by_len.get(N, [])
        
        if not candidates:
            # If no candidates of exact length, fall back to argmax
            decoded = []
            for prob in adjusted_probs:
                idx = torch.argmax(prob).item()
                decoded.append(label_map[idx])
            return "".join(decoded), 0.5
            
        if raw_str is None:
            raw_str = "".join(label_map[torch.argmax(p).item()] for p in adjusted_probs)

        # 词典预筛选剪枝，剔除编辑距离和混淆距离相差过大的无关词汇，加速查词典计算
        pruned_candidates = []
        for word in candidates:
            comp = self.word_compatibility_score(raw_str, word)
            if comp > -900.0:
                pruned_candidates.append(word)

        # 若全部被剪枝，回退至原始候选词的前 20 个或直接做 argmax
        if not pruned_candidates:
            decoded = []
            for prob in adjusted_probs:
                idx = torch.argmax(prob).item()
                decoded.append(label_map[idx])
            return "".join(decoded), 0.08
            
        best_word = None
        max_log_prob = -9999.0
        
        for word in pruned_candidates:
            log_prob_sum = 0.0
            for i, char in enumerate(word):
                prob_char = adjusted_probs[i]
                
                # Case-insensitive probability aggregation
                p_lower = prob_char[char_to_idx.get(char.lower(), 0)].item()
                p_upper = prob_char[char_to_idx.get(char.upper(), 0)].item()
                p_combined = p_lower + p_upper
                
                log_prob_sum += np.log(p_combined + 1e-12)
                
            if log_prob_sum > max_log_prob:
                max_log_prob = log_prob_sum
                best_word = word
                
        # Confidence score estimate based on average probability per character
        avg_prob = np.exp(max_log_prob / N)
        
        # If the best word joint probability is very low, it might be a name or gibberish.
        # If avg_prob < 0.1, we might want to fall back to argmax, but normally we trust the dictionary.
        if avg_prob < 0.02:
            decoded = []
            for prob in adjusted_probs:
                idx = torch.argmax(prob).item()
                decoded.append(label_map[idx])
            return "".join(decoded), avg_prob
            
        # Capitalization reconstruction based on original adjusted probabilities
        final_word = []
        for i, char in enumerate(best_word):
            prob_char = adjusted_probs[i]
            p_lower = prob_char[char_to_idx.get(char.lower(), 0)].item()
            p_upper = prob_char[char_to_idx.get(char.upper(), 0)].item()
            if p_upper > p_lower:
                final_word.append(char.upper())
            else:
                final_word.append(char.lower())
                
        return "".join(final_word), avg_prob

    def fold_digit_confusions_to_alpha(self, probs):
        folded_probs = []
        digits_indices = [char_to_idx[d] for d in "0123456789"]
        for prob in probs:
            folded = prob.clone()
            for digit, letters in DIGIT_TO_ALPHA_CONFUSIONS.items():
                digit_idx = char_to_idx[digit]
                share = folded[digit_idx] / float(len(letters))
                for letter in letters:
                    folded[char_to_idx[letter]] += share
                folded[digit_idx] = 0.0

            for idx in digits_indices:
                folded[idx] = 0.0

            s = folded.sum()
            if s > 0:
                folded /= s
            folded_probs.append(folded)
        return folded_probs

    def is_confusable_with_word_char(self, raw_char, word_char):
        raw_lower = raw_char.lower()
        word_lower = word_char.lower()
        if raw_lower == word_lower:
            return True
        if (raw_lower, word_lower) in CONFUSING_SET:
            return True
        if raw_char in DIGIT_TO_ALPHA_CONFUSIONS:
            return word_char in DIGIT_TO_ALPHA_CONFUSIONS[raw_char]
        return False

    def word_compatibility_score(self, raw_str, word):
        if len(raw_str) != len(word):
            return -999.0

        score = 0.0
        hard_mismatches = 0
        for raw_char, word_char in zip(raw_str, word):
            if raw_char.lower() == word_char.lower():
                score += 1.0
            elif self.is_confusable_with_word_char(raw_char, word_char):
                score += 0.72
            else:
                hard_mismatches += 1
                score -= 1.0

        if hard_mismatches > max(1, len(word) // 3):
            return -999.0
        return score

    def try_alpha_lexicon_decode(self, probs, aspect_ratios, relative_heights, raw_str):
        if len(self.dictionary) == 0 or len(raw_str) < 2:
            return None, 0.0
        if not any(c.isalpha() for c in raw_str):
            return None, 0.0

        alpha_probs = self.fold_digit_confusions_to_alpha(probs)
        alpha_probs = self.apply_geometry_corrections(alpha_probs, aspect_ratios, relative_heights, "alpha")
        decoded, confidence = self.joint_probability_decode(alpha_probs, raw_str)
        decoded_lower = decoded.lower()
        if decoded_lower not in self.dictionary or len(decoded_lower) != len(raw_str):
            return None, confidence

        compatibility = self.word_compatibility_score(raw_str, decoded_lower)
        min_compatibility = max(1.4, len(raw_str) * 0.42)
        if confidence >= 0.06 and compatibility >= min_compatibility:
            return decoded, confidence
        return None, confidence

    def detect_pattern(self, raw_str):
        """
        Dynamically classify the pattern based on character counts and formatting:
        - id_card, phone_number, license_plate, license_plate_no_cn, numeric, alpha, neutral
        """
        n = len(raw_str)
        if n == 0:
            return "neutral"
            
        digits_count = sum(c.isdigit() for c in raw_str)
        letters_count = sum(c.isalpha() for c in raw_str)
        
        # 1. Check ID Card (18 chars, mostly digits)
        if n == 18 and digits_count >= 13:
            return "id_card"
            
        # 2. Check Mobile Phone Number (11 chars, starts with 1-like digit, mostly digits)
        if n == 11 and digits_count >= 8 and raw_str[0] in ('1', 'l', 'I', 'i'):
            return "phone_number"
            
        # A plate mask forces a letter. A digit alone is not evidence of a plate.
        if raw_str.isdigit():
            return "numeric"

        # 3. Check Chinese License Plate (7 or 8 chars, pos 1 is city letter or letter-like, mostly digits)
        if (n == 7 or n == 8) and (raw_str[1].isalpha() or raw_str[1] in ('8', '0', '3', '6', '2', '5')) and digits_count >= 4:
            return "license_plate"
            
        # 4. Check License Plate without Chinese Character (6 or 7 chars, starts with letter or letter-like, mostly digits)
        if n == 6 and (raw_str[0].isalpha() or raw_str[0] in ('8', '0', '3', '6', '2', '5')) and digits_count >= 4:
            return "license_plate_no_cn"
        if n == 7 and (raw_str[0].isalpha() or raw_str[0] in ('8', '0', '3', '6', '2', '5')) and (raw_str[1].isalpha() or raw_str[1] in ('8', '0', '3', '6', '2', '5')) and digits_count >= 4:
            return "license_plate_no_cn"
            
        # 5. Check Pure Numeric (strictly dominated by digits, ratio >= 0.8)
        if digits_count >= n * 0.8:
            return "numeric"
            
        # 6. Check Alphabetical Word (strictly dominated by letters, ratio >= 0.6)
        if letters_count >= n * 0.6:
            return "alpha"
            
        return "neutral"

    def apply_pattern_mask(self, probs, pattern):
        """
        Apply pattern-specific probability masks to guide CNN outputs.
        """
        n = len(probs)
        masked_probs = [p.clone() for p in probs]
        
        digits_indices = [char_to_idx[d] for d in "0123456789"]
        letters_indices = [char_to_idx[l] for l in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"]
        uppercase_indices = [char_to_idx[l] for l in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
        lowercase_indices = [char_to_idx[l] for l in "abcdefghijklmnopqrstuvwxyz"]
        
        # For strictly uppercase formats, fold lowercase probabilities into uppercase first
        if pattern in ("id_card", "license_plate", "license_plate_no_cn"):
            for upper, lower in zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz"):
                u_idx = char_to_idx[upper]
                l_idx = char_to_idx[lower]
                for i in range(n):
                    masked_probs[i][u_idx] += masked_probs[i][l_idx]
                    masked_probs[i][l_idx] = 0.0
                    
        if pattern == "id_card":
            # First 17 positions are strictly digits
            for i in range(17):
                for idx in letters_indices:
                    masked_probs[i][idx] = 0.0
            # 18th position is digits or uppercase 'X'
            for idx in lowercase_indices:
                masked_probs[17][idx] = 0.0
            for idx in uppercase_indices:
                if idx != char_to_idx['X']:
                    masked_probs[17][idx] = 0.0
                    
        elif pattern == "phone_number":
            # First char is always '1'
            for idx in range(62):
                if idx != char_to_idx['1']:
                    masked_probs[0][idx] = 0.0
            # All others strictly digits
            for i in range(1, 11):
                for idx in letters_indices:
                    masked_probs[i][idx] = 0.0
                    
        elif pattern == "license_plate":
            # Pos 0: Chinese province character placeholder (we don't restrict to digits, but mask lowercase letters)
            for idx in lowercase_indices:
                masked_probs[0][idx] = 0.0
            # Pos 1: City code (strictly uppercase letter, exclude 'I' and 'O')
            for idx in digits_indices:
                masked_probs[1][idx] = 0.0
            for idx in lowercase_indices:
                masked_probs[1][idx] = 0.0
            for c in ('I', 'O'):
                masked_probs[1][char_to_idx[c]] = 0.0
                
            # Pos 2 to N-1: Uppercase letters or digits. Lowercase and illegal letters (I, O) are forbidden.
            for i in range(2, n):
                for idx in lowercase_indices:
                    masked_probs[i][idx] = 0.0
                for c in ('I', 'i', 'O', 'o'):
                    masked_probs[i][char_to_idx[c]] = 0.0
                    
        elif pattern == "license_plate_no_cn":
            # Pos 0 must be uppercase letter (if n==7, pos 0 and 1 are letters). Exclude 'I' and 'O'.
            letter_pos_count = 2 if n == 7 else 1
            for i in range(letter_pos_count):
                for idx in digits_indices:
                    masked_probs[i][idx] = 0.0
                for idx in lowercase_indices:
                    masked_probs[i][idx] = 0.0
                for c in ('I', 'O'):
                    masked_probs[i][char_to_idx[c]] = 0.0
                    
            # Remaining positions are uppercase letters or digits. Lowercase and illegal letters (I, O) are forbidden.
            for i in range(letter_pos_count, n):
                for idx in lowercase_indices:
                    masked_probs[i][idx] = 0.0
                for c in ('I', 'i', 'O', 'o'):
                    masked_probs[i][char_to_idx[c]] = 0.0
                    
        elif pattern == "numeric":
            # All characters must be digits
            for i in range(n):
                for idx in letters_indices:
                    masked_probs[i][idx] = 0.0
                    
        elif pattern == "alpha":
            # All characters must be letters
            for i in range(n):
                for idx in digits_indices:
                    masked_probs[i][idx] = 0.0
                    
        # Re-normalize probability distributions
        for i in range(n):
            s = masked_probs[i].sum()
            if s > 0:
                masked_probs[i] /= s
                
        return masked_probs

    def decode_sequence(self, raw_probs, aspect_ratios, relative_heights):
        """
        Full decoding pipeline using Dynamic Pattern Matching:
        1. Get raw prediction.
        2. Detect formatting pattern.
        3. Apply pattern probability masks.
        4. Apply geometry adjustments.
        5. Run joint probability lexicon matching or dynamic argmax.
        """
        # Convert to pytorch tensor if they are numpy arrays
        probs = [torch.tensor(p) if not isinstance(p, torch.Tensor) else p for p in raw_probs]
        
        # 1. Get raw string
        raw_chars = [label_map[torch.argmax(p).item()] for p in probs]
        raw_str = "".join(raw_chars)
        
        # 2. Detect pattern
        pattern = self.detect_pattern(raw_str)
        if raw_str.isdigit():
            # Preserve digit sequences, including IDs and telephone numbers.
            return raw_str, raw_str, pattern
        
        # 3. Apply pattern mask first
        masked_probs = self.apply_pattern_mask(probs, pattern)
        
        # 4. Map pattern to geom_context
        geom_context = "neutral"
        if pattern == "numeric":
            geom_context = "numeric"
        elif pattern == "alpha":
            geom_context = "alpha"
            
        adjusted_probs = self.apply_geometry_corrections(masked_probs, aspect_ratios, relative_heights, geom_context)
        
        # Calculate minimum character confidence in raw prediction
        raw_confs = [torch.max(p).item() for p in probs]
        min_conf = min(raw_confs) if raw_confs else 0.0

        # 5. Decode
        structured_patterns = {"id_card", "phone_number", "license_plate", "license_plate_no_cn", "numeric"}
        alpha_decoded = None
        if pattern not in structured_patterns:
            alpha_decoded, _ = self.try_alpha_lexicon_decode(probs, aspect_ratios, relative_heights, raw_str)

        # A majority of letters alone does not justify deleting digits from a
        # model number. Require a matching word before accepting this mask.
        mixed = pattern in ("alpha", "neutral") and any(ch.isdigit() for ch in raw_str)
        if pattern == "alpha" and mixed and alpha_decoded is None:
            return raw_str, raw_str, "neutral"

        if alpha_decoded is not None:
            decoded_str = alpha_decoded
            pattern = "alpha"
            conf = 1.0
        elif pattern == "alpha" and len(self.dictionary) > 0 and min_conf <= 0.95:
            # English word: run spelling check
            decoded_str, conf = self.joint_probability_decode(adjusted_probs, raw_str)
        else:
            # Other structured patterns or high confidence alpha, or neutral: do argmax on adjusted
            decoded_chars = []
            for i, p in enumerate(adjusted_probs):
                source = raw_str[i]
                candidate = label_map[torch.argmax(p).item()]
                if pattern == "neutral" and candidate.isdigit() != source.isdigit():
                    # Without a word or format match, require both a round
                    # glyph and independent O/o evidence to reinterpret zero.
                    round_o = (source == "0" and candidate.lower() == "o"
                               and aspect_ratios[i] >= .77
                               and probs[i][char_to_idx["O"]] + probs[i][char_to_idx["o"]] >= .25)
                    if not round_o:
                        candidate = source
                decoded_chars.append(candidate)
            decoded_str = "".join(decoded_chars)
            conf = 1.0
            
        # A guessed format cannot overrule a strong reading or create an
        # unsupported substitute by renormalizing a nearly empty mask.
        if (pattern in structured_patterns or mixed) and raw_str != decoded_str:
            for source, target, p in zip(raw_str, decoded_str, probs):
                if source.lower() == target.lower():
                    continue
                support = float(p[char_to_idx[target]])
                if target.isalpha():
                    support += float(p[char_to_idx[target.swapcase()]])
                if p[char_to_idx[source]] >= 0.90 or support < 0.10:
                    return raw_str, raw_str, "neutral"

        return raw_str, decoded_str, pattern
