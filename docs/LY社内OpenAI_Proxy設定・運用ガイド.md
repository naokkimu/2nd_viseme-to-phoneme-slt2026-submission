# LY社内OpenAI Proxy設定・運用ガイド

## 📋 概要

このガイドでは、LY社内OpenAI Proxy Key（21z-形式）を使用したOpenAI APIの設定・テスト・運用方法について説明します。

## 🚀 初期設定（ステップバイステップ）

### ステップ 1: 事前準備

#### 1-1. OpenAI SDK のインストール（v1.x）

```bash
# 仮想環境の作成
python -m venv .venv

# 仮想環境のアクティベート
source .venv/bin/activate  # macOS/Linux
# または
.venv\Scripts\activate     # Windows

# OpenAI SDK のインストール
pip install --upgrade openai python-dotenv
```

#### 1-2. バージョン確認

```bash
pip show openai
# 期待されるバージョン: 1.x系
```

### ステップ 2: 環境変数の設定

#### 2-1. .envファイルの作成

プロジェクトルートに `.env` ファイルを作成：

```env
<REDACTED>
OPENAI_BASE_URL=https://openai-proxy-apigw-genai.api.linecorp.com/v1
```

#### 2-2. .gitignoreの設定

`.gitignore` にAPIキーが含まれるファイルを追加：

```gitignore
.env
*.env
.venv/
```

### ステップ 3: テストコードの作成

`test_openai_proxy.py` ファイルを作成：

```python
import os
from openai import OpenAI

# 既存の環境変数をクリア
if 'OPENAI_API_KEY' in os.environ:
    del os.environ['OPENAI_API_KEY']
if 'OPENAI_BASE_URL' in os.environ:
    del os.environ['OPENAI_BASE_URL']

# .envファイルから環境変数を読み込む
try:
    from dotenv import load_dotenv
    load_dotenv(override=True)  # 既存の環境変数を上書き
    print("✅ .envファイルを読み込みました")
except ImportError:
    print("⚠️ python-dotenvがインストールされていません")

# 環境変数の確認
api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL")

print("🔧 OpenAI Proxy設定:")
print(f"   API Key: {api_key[:10]}...{api_key[-3:] if api_key else 'None'}")
print(f"   Base URL: {base_url}")
print()

if not api_key:
    print("🔴 エラー: OPENAI_API_KEYが設定されていません")
    exit(1)

if not base_url:
    print("🔴 エラー: OPENAI_BASE_URLが設定されていません")
    exit(1)

client = OpenAI(
    api_key=api_key,
    base_url=base_url,
)

try:
    resp = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "user", "content": "こんにちは、これはLY研究所のプロキシ経由のテストです。"},
        ],
    )

    print("🟢 応答内容:")
    print(resp.choices[0].message.content)
    print()
    print("✅ LY社内OpenAI Proxyの接続に成功しました！")

except Exception as e:
    print(f"🔴 エラーが発生しました: {e}")
    print()
    print("対処方法:")
    print("- APIキーが正しいか確認してください")
    print("- Base URLが正しく設定されているか確認してください")
    print("- ネットワーク接続を確認してください")
    print("- Slack #z-openai_status_checker でサービス状況を確認してください")
```

### ステップ 4: 実行テスト

```bash
# 仮想環境をアクティベート
source .venv/bin/activate

# テストスクリプト実行
python test_openai_proxy.py
```

#### 期待される出力例

```
✅ .envファイルを読み込みました
🔧 OpenAI Proxy設定:
   API Key: 21zGbBTdD5...fPp
   Base URL: https://openai-proxy-apigw-genai.api.linecorp.com/v1

🟢 応答内容:
こんにちは！こちらはAIアシスタントです。何かお手伝いできることがあれば教えてください。

✅ LY社内OpenAI Proxyの接続に成功しました！
```

## 🔧 本番運用での設定

### 基本的な使用方法

```python
import os
from openai import OpenAI
from dotenv import load_dotenv

# 環境変数の読み込み
load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
)

# Chat Completions API の使用例
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {"role": "system", "content": "あなたは親切なアシスタントです。"},
        {"role": "user", "content": "質問をここに入力"}
    ],
    temperature=0.7,
    max_tokens=1000
)

print(response.choices[0].message.content)
```

### 利用可能なモデル

| モデル名 | 説明 | 用途 |
|---------|------|------|
| gpt-4o | 最新のGPT-4 Omni | 汎用的なタスク、推奨 |
| gpt-4 | GPT-4 | 高品質な応答が必要な場合 |
| gpt-3.5-turbo | GPT-3.5 Turbo | 軽量なタスク |

⚠️ **使用不可モデル**: Assistants API、Fine-tuning、Threads API は利用できません

## 🚨 トラブルシューティング

### よくあるエラーと対処法

| エラー | 原因 | 解決策 |
|--------|------|--------|
| `401 Unauthorized` | APIキー/モデル名誤り | キー・URL・モデル名を確認 |
| `ModuleNotFoundError` | SDK未インストール | `pip install openai` |
| `APIConnectionError` | base_url未設定/DNS問題 | base_urlを確認 |
| `InvalidRequestError: model not available` | 利用不可モデル | 対応モデルを使用 |
| 応答なし/タイムアウト | プロキシ障害 | Slack #z-openai_status_checker確認 |

### デバッグ用コマンド

```bash
# 環境変数の確認
echo $OPENAI_API_KEY
echo $OPENAI_BASE_URL

# .envファイルの確認
cat .env

# インストール済みパッケージの確認
pip list | grep openai
```

## 🔒 セキュリティとベストプラクティス

### セキュリティ対策

1. **APIキーの管理**
   - `.env`ファイルを`.gitignore`に追加
   - 本番環境では環境変数または Secret Manager を使用
   - APIキーを直接コードに記載しない

2. **GitHub連携時の注意**
   - Secret scanning を有効化
   - Private repository を使用
   - コミット前に`.env`が除外されていることを確認

### CI/CD環境での設定

```yaml
# GitHub Actions例
env:
  <REDACTED>
  OPENAI_BASE_URL: ${{ secrets.OPENAI_BASE_URL }}
```

## 📊 使用量監視

- **監視方法**: Slack #z-openai_status_checker チャンネルで状況確認
- **制限情報**: API管理者に使用量制限を確認
- **障害情報**: メンテナンス・障害情報はSlackで通知

## 🔄 継続運用のチェックリスト

### 日常運用

- [ ] 定期的なテストスクリプト実行
- [ ] Slackチャンネルでの障害情報確認
- [ ] 使用量の定期的な確認

### プロジェクト開始時

- [ ] 仮想環境の作成
- [ ] 必要なパッケージのインストール
- [ ] `.env`ファイルの設定
- [ ] `.gitignore`の設定
- [ ] 接続テストの実行

### プロジェクト終了時

- [ ] APIキーの確認・削除（必要に応じて）
- [ ] 仮想環境のクリーンアップ
- [ ] 一時ファイルの削除

## 📚 参考情報

- **OpenAI SDK ドキュメント**: https://github.com/openai/openai-python
- **LY社内Slack**: #z-openai_status_checker
- **サポート**: API管理者まで連絡

## 📝 更新履歴

| 日付 | バージョン | 変更内容 |
|------|------------|----------|
| 2025-01-26 | 1.0.0 | 初版作成 |

---

## 🆘 困った時は

1. このドキュメントのトラブルシューティングを確認
2. Slack #z-openai_status_checker でサービス状況を確認
3. API管理者に相談
4. 必要に応じてテストスクリプトでデバッグ

**Happy Coding! 🚀** 