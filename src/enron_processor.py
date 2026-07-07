import os
import re
import requests
import tarfile
import email
import nltk
from nltk.util import ngrams
from collections import defaultdict
import math
import random
import json
from typing import List, Dict, Tuple, Set

class EnronCorpusProcessor:
    """Enron Email Corpusの処理と言語モデル構築クラス"""
    
    def __init__(self, data_dir: str = "enron_data", sample_size: int = 10000):
        """
        Args:
            data_dir: Enronデータを保存するディレクトリ
            sample_size: 処理するメールの数
        """
        self.data_dir = data_dir
        self.sample_size = sample_size
        self.sentences = []
        self.test_sentences = []
        self.bigram_model = defaultdict(float)
        self.trigram_model = defaultdict(float)
        
    def download_corpus(self):
        """Enron Email Corpusをダウンロードして展開"""
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
            
        # データが既に存在するか確認
        if os.path.exists(f"{self.data_dir}/maildir") or os.path.exists("enron_data/maildir"):
            print("Enron corpus already downloaded and extracted.")
            # プロジェクトルートにデータがある場合、そちらを使用
            if os.path.exists("enron_data/maildir") and not os.path.exists(f"{self.data_dir}/maildir"):
                print("Using existing Enron data from project root")
                self.data_dir = "enron_data"
            return
            
        # ダウンロードURL
        enron_url = "https://www.cs.cmu.edu/~enron/enron_mail_20150507.tar.gz"
        tar_path = f"{self.data_dir}/enron_mail.tar.gz"
        
        print("Downloading Enron Email Corpus (this may take a while)...")
        response = requests.get(enron_url, stream=True)
        with open(tar_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        print("Extracting files...")
        with tarfile.open(tar_path) as tar:
            tar.extractall(path=self.data_dir)
            
        print("Downloaded and extracted Enron Email Corpus.")
        
    def process_emails(self):
        """Enronのメールを処理して文章を抽出"""
        if not self.sentences:
            maildir_path = f"{self.data_dir}/maildir"
            if not os.path.exists(maildir_path):
                raise FileNotFoundError(f"Enron corpus not found at {maildir_path}. Please download it first.")
            
            print("Processing Enron emails...")
            all_emails = []
            
            # maildir以下の全ファイルを再帰的に探索
            for root, dirs, files in os.walk(maildir_path):
                for file in files:
                    if not file.startswith('.'):  # 隠しファイルを除外
                        all_emails.append(os.path.join(root, file))
            
            # サンプルサイズ分ランダムに選択
            sampled_emails = random.sample(all_emails, min(self.sample_size, len(all_emails)))
            
            # メールの処理
            for email_path in sampled_emails:
                try:
                    with open(email_path, 'r', encoding='latin1') as f:
                        msg = email.message_from_string(f.read())
                        
                    # 本文の抽出
                    body = ""
                    if msg.is_multipart():
                        for part in msg.walk():
                            if part.get_content_type() == "text/plain":
                                body = part.get_payload(decode=True).decode('latin1', errors='ignore')
                                break
                    else:
                        body = msg.get_payload(decode=True).decode('latin1', errors='ignore')
                    
                    # 文に分割して処理
                    for line in body.split('\n'):
                        line = line.strip()
                        if line and not line.startswith('>'):  # 引用を除外
                            # 基本的なクリーニング
                            line = re.sub(r'[^\w\s\']', ' ', line.lower())
                            line = re.sub(r'\s+', ' ', line).strip()
                            
                            if len(line.split()) > 3:  # 短すぎる文は除外
                                self.sentences.append(line.split())
                except Exception as e:
                    # 処理中のエラーを無視して続行
                    continue
            
            # テスト用と学習用に分割
            num_test = min(500, len(self.sentences) // 10)
            self.test_sentences = random.sample(self.sentences, num_test)
            # テストに使用した文を学習データから除外
            test_set = set(' '.join(s) for s in self.test_sentences)
            self.sentences = [s for s in self.sentences if ' '.join(s) not in test_set]
            
            print(f"Processed {len(self.sentences)} sentences from Enron corpus.")
            print(f"Reserved {len(self.test_sentences)} sentences for testing.")
            
    def build_ngram_models(self):
        """bi-gramとtri-gramモデルを構築"""
        if not self.sentences:
            self.process_emails()
            
        print("Building n-gram models...")
        
        # 単語頻度カウント用の辞書
        word_counts = defaultdict(int)
        
        # bi-gramの構築
        for sentence in self.sentences:
            # 単語頻度のカウント
            for word in sentence:
                word_counts[word] += 1
                
            # bi-gramの処理
            for bigram in ngrams(sentence, 2):
                self.bigram_model[' '.join(bigram)] += 1
                
            # tri-gramの処理（文が3語以上の場合）
            if len(sentence) >= 3:
                for trigram in ngrams(sentence, 3):
                    self.trigram_model[' '.join(trigram)] += 1
        
        # 頻度を確率に変換
        bigram_total = sum(self.bigram_model.values())
        for key in self.bigram_model:
            self.bigram_model[key] = math.log(self.bigram_model[key] / bigram_total)
            
        trigram_total = sum(self.trigram_model.values())
        if trigram_total > 0:
            for key in self.trigram_model:
                self.trigram_model[key] = math.log(self.trigram_model[key] / trigram_total)
        
        # 頻出単語の抽出（最低10回以上出現、かつ標準辞書に含まれない単語）
        self.frequent_special_words = {}
        standard_words = set(nltk.corpus.words.words())
        for word, count in sorted(word_counts.items(), key=lambda x: x[1], reverse=True):
            # 単語が英字のみで構成され、標準辞書にない、かつ10回以上出現
            if (count >= 10 and word.isalpha() and word.lower() not in standard_words 
                and len(word) > 2 and not word.isupper()):
                self.frequent_special_words[word] = count
                
        print(f"Found {len(self.frequent_special_words)} frequent special words in Enron corpus")
        print("N-gram models built successfully.")
        
    def save_models(self, output_dir: str = "enron_models"):
        """構築したモデルを保存"""
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        # bi-gramモデルの保存
        with open(f"{output_dir}/enron_bigram.json", 'w') as f:
            # 辞書のキーはスペースを含む文字列なので、そのまま保存
            json.dump(self.bigram_model, f)
            
        # tri-gramモデルの保存
        with open(f"{output_dir}/enron_trigram.json", 'w') as f:
            json.dump(self.trigram_model, f)
            
        # 頻出特殊単語の保存
        if hasattr(self, 'frequent_special_words'):
            with open(f"{output_dir}/enron_special_words.json", 'w') as f:
                json.dump(self.frequent_special_words, f, indent=2)
            
        # テスト文の保存
        with open(f"{output_dir}/enron_test_sentences.json", 'w') as f:
            test_data = {"test_cases": []}
            for i, sentence in enumerate(self.test_sentences):
                test_data["test_cases"].append({
                    "id": f"enron_{i}",
                    "context": {
                        "theme": "email_communication",
                        "situation": "business_email"
                    },
                    "target_sentence": " ".join(sentence)
                })
            json.dump(test_data, f, indent=2)
            
        print(f"Models and test sentences saved to {output_dir}/")
        
def main():
    """メイン実行関数"""
    # 必要なNLTKデータをダウンロード
    try:
        nltk.download('words', quiet=True)
        print("Downloaded NLTK words corpus")
    except Exception as e:
        print(f"Warning: Could not download NLTK words corpus: {str(e)}")
        print("Will proceed without specialized dictionary filtering")
    
    processor = EnronCorpusProcessor(data_dir="../enron_data", sample_size=20000)
    # ダウンロードステップをスキップし、既存のデータを使用
    print("Using existing Enron data at ../enron_data")
    # processor.download_corpus()
    processor.process_emails()
    processor.build_ngram_models()
    processor.save_models()
    
if __name__ == "__main__":
    main() 