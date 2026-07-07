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
    load_dotenv(override=True)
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
    raise SystemExit(1)

if not base_url:
    print("🔴 エラー: OPENAI_BASE_URLが設定されていません")
    raise SystemExit(1)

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
    raise SystemExit(2)

