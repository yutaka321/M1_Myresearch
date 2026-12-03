# ベースとなるPythonのバージョン（必要に応じて変更してください）
FROM python:3.12-slim

# pyroomacousticsなどの音響信号処理ライブラリに必要なシステムパッケージをインストール
RUN apt-get update && apt-get install -y \
    build-essential \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# 作業ディレクトリの設定
WORKDIR /workspace

# requirements.txtだけを先にコピーしてインストール（ビルドの高速化のため）
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ※コードや結果ファイルはコピーせず、後述のComposeで「同期（マウント）」させます