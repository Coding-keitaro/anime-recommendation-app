"""
MyAnimeList Scraper via Jikan API
==================================
Jikan (https://api.jikan.moe/v4) を使って MAL の人気アニメと
ユーザーレビューを取得し、anime_reviews.json と互換性のある形式で保存する。

Jikan のレートリミット: 3リクエスト/秒、60リクエスト/分

使い方:
  python scraper/mal_scraper.py --total-anime 100 --max-reviews 10
"""

import json
import time
import logging
from pathlib import Path
from datetime import datetime

import requests

# ロギング設定
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("mal_scraper.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

# Jikan API 設定
JIKAN_BASE_URL = "https://api.jikan.moe/v4"
OUTPUT_DIR = Path("data")
OUTPUT_FILE = OUTPUT_DIR / "mal_anime_reviews.json"

# レートリミット設定（Jikan: 3 req/sec, 60 req/min）
RATE_LIMIT_PER_SEC = 3
RATE_LIMIT_PER_MIN = 60
MIN_INTERVAL_SEC = 1.0 / RATE_LIMIT_PER_SEC  # ~0.34秒


# ─────────────────────────────────────────
# レートリミッター
# ─────────────────────────────────────────

class RateLimiter:
    """スライディングウィンドウ方式のレートリミッター（秒・分の二段階）。"""

    def __init__(self):
        self.per_sec_timestamps: list[float] = []
        self.per_min_timestamps: list[float] = []

    def wait_if_needed(self) -> None:
        now = time.time()

        # 1秒ウィンドウの古いタイムスタンプを削除
        self.per_sec_timestamps = [ts for ts in self.per_sec_timestamps if now - ts < 1.0]
        # 1分ウィンドウの古いタイムスタンプを削除
        self.per_min_timestamps = [ts for ts in self.per_min_timestamps if now - ts < 60.0]

        # 秒制限チェック
        if len(self.per_sec_timestamps) >= RATE_LIMIT_PER_SEC:
            oldest = self.per_sec_timestamps[0]
            sleep_sec = 1.0 - (now - oldest) + 0.05
            if sleep_sec > 0:
                logger.debug("秒レートリミット: %.2f秒待機", sleep_sec)
                time.sleep(sleep_sec)
                now = time.time()
                self.per_sec_timestamps = [ts for ts in self.per_sec_timestamps if now - ts < 1.0]
                self.per_min_timestamps = [ts for ts in self.per_min_timestamps if now - ts < 60.0]

        # 分制限チェック
        if len(self.per_min_timestamps) >= RATE_LIMIT_PER_MIN:
            oldest = self.per_min_timestamps[0]
            sleep_sec = 60.0 - (now - oldest) + 0.5
            if sleep_sec > 0:
                logger.warning("分レートリミット: %.1f秒待機", sleep_sec)
                time.sleep(sleep_sec)

        ts = time.time()
        self.per_sec_timestamps.append(ts)
        self.per_min_timestamps.append(ts)


# ─────────────────────────────────────────
# Jikan APIクライアント
# ─────────────────────────────────────────

class JikanClient:
    """Jikan v4 REST APIクライアント。"""

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({"Accept": "application/json"})
        self.rate_limiter = RateLimiter()

    def _get(self, endpoint: str, params: dict | None = None, max_retries: int = 4) -> dict:
        """GETリクエストを送信する（リトライ付き）。"""
        self.rate_limiter.wait_if_needed()
        url = f"{JIKAN_BASE_URL}/{endpoint}"

        for attempt in range(max_retries):
            try:
                response = self.session.get(url, params=params, timeout=30)

                if response.status_code == 429:
                    retry_after = int(response.headers.get("Retry-After", 60))
                    logger.warning("レートリミット(429): %d秒後にリトライ...", retry_after)
                    time.sleep(retry_after)
                    self.rate_limiter.wait_if_needed()
                    continue

                if response.status_code in (500, 503):
                    wait = 2 ** attempt
                    logger.warning("サーバーエラー(%d): %d秒後にリトライ...", response.status_code, wait)
                    time.sleep(wait)
                    continue

                response.raise_for_status()
                return response.json()

            except requests.exceptions.RequestException as exc:
                logger.error("リクエストエラー (attempt %d/%d): %s", attempt + 1, max_retries, exc)
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)

        logger.error("最大リトライ回数に達しました: %s", url)
        return {}

    def fetch_top_anime(self, total: int = 100) -> list[dict]:
        """MAL人気アニメを上位から取得する（topエンドポイント使用）。"""
        all_anime: list[dict] = []
        page = 1
        per_page = 25  # Jikan の上限

        while len(all_anime) < total:
            logger.info("トップアニメ取得中: page=%d (累計%d/%d件)", page, len(all_anime), total)
            data = self._get("top/anime", params={"page": page, "limit": per_page, "type": "tv"})

            items = data.get("data", [])
            if not items:
                logger.warning("データが空のため取得終了")
                break

            all_anime.extend(items)

            pagination = data.get("pagination", {})
            if not pagination.get("has_next_page", False):
                break

            page += 1

        return all_anime[:total]

    def fetch_reviews_for_anime(self, mal_id: int, max_reviews: int = 10) -> list[dict]:
        """指定アニメのレビューを取得する。"""
        all_reviews: list[dict] = []
        page = 1

        while len(all_reviews) < max_reviews:
            data = self._get(f"anime/{mal_id}/reviews", params={"page": page})
            items = data.get("data", [])

            if not items:
                break

            all_reviews.extend(items)

            pagination = data.get("pagination", {})
            if not pagination.get("has_next_page", False) or len(all_reviews) >= max_reviews:
                break

            page += 1

        return all_reviews[:max_reviews]


# ─────────────────────────────────────────
# データ整形
# ─────────────────────────────────────────

def _extract_genres(anime: dict) -> list[str]:
    genres = []
    for field in ("genres", "themes", "demographics"):
        for item in anime.get(field) or []:
            name = item.get("name")
            if name:
                genres.append(name)
    return genres


def _extract_tags(anime: dict) -> list[dict]:
    """MAL の themes/demographics をタグとして返す。"""
    tags = []
    for field in ("themes", "demographics", "explicit_genres"):
        for item in anime.get(field) or []:
            tags.append({
                "id": item.get("mal_id"),
                "name": item.get("name", ""),
                "category": field,
                "rank": 0,
                "is_general_spoiler": False,
                "is_media_spoiler": False,
            })
    return tags


def build_anime_record(anime: dict, reviews: list[dict]) -> dict:
    """Jikanのアニメ情報とレビューを統一フォーマットのレコードに変換する。"""
    # タイトル
    title_obj = anime.get("title") or ""
    titles = anime.get("titles") or []
    english_title = next(
        (t["title"] for t in titles if t.get("type") == "English"), None
    )
    native_title = next(
        (t["title"] for t in titles if t.get("type") == "Japanese"), None
    )

    # スコア: MAL は 10点満点 → 100点満点に変換
    score_raw = anime.get("score")
    average_score = int(score_raw * 10) if score_raw else None

    # 開始年
    start_year = None
    aired = anime.get("aired") or {}
    prop = aired.get("prop") or {}
    from_prop = prop.get("from") or {}
    if from_prop.get("year"):
        start_year = from_prop["year"]

    # レビュー整形
    cleaned_reviews = []
    for r in reviews:
        # レビュー本文
        body = ""
        review_entry = r.get("review") or r.get("body") or ""
        if isinstance(review_entry, dict):
            body = review_entry.get("body", "")
        else:
            body = str(review_entry)

        # MAL スコア（レビュアーの評点: /10）
        reviewer_score = None
        scores = r.get("scores") or {}
        if scores:
            # overall スコアを優先
            reviewer_score = scores.get("overall") or scores.get("story")

        if not body:
            continue

        cleaned_reviews.append({
            "id": r.get("mal_id"),
            "summary": "",           # Jikan v4 はサマリーフィールドなし
            "body": body,
            "rating": r.get("votes"),      # 「参考になった」票数
            "rating_amount": r.get("votes"),
            "score": reviewer_score,
            "created_at": r.get("date"),
            "reviewer": (r.get("user") or {}).get("username"),
        })

    return {
        "id": anime.get("mal_id"),
        "title": {
            "romaji": title_obj,
            "english": english_title,
            "native": native_title,
        },
        "description": anime.get("synopsis") or "",
        "average_score": average_score,
        "popularity": anime.get("members"),   # MAL のメンバー数を人気度として使用
        "genres": _extract_genres(anime),
        "tags": _extract_tags(anime),
        "start_year": start_year,
        "status": anime.get("status"),
        "episodes": anime.get("episodes"),
        "format": anime.get("type"),
        "reviews": cleaned_reviews,
        "review_count": len(cleaned_reviews),
        "source": "MyAnimeList (Jikan API)",
        "mal_url": anime.get("url"),
    }


# ─────────────────────────────────────────
# メイン処理
# ─────────────────────────────────────────

def scrape(total_anime: int = 100, max_reviews_per_anime: int = 10) -> None:
    """メインのスクレイピング処理。"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    client = JikanClient()
    results: list[dict] = []

    # ── Step 1: トップアニメ一覧取得 ──
    logger.info("=== Step 1: MAL トップアニメ一覧を取得 (上位%d件) ===", total_anime)
    anime_list = client.fetch_top_anime(total=total_anime)
    logger.info("取得完了: %d件のアニメ", len(anime_list))

    # ── Step 2: 各アニメのレビュー取得 ──
    logger.info("=== Step 2: 各アニメのレビューを取得 ===")
    for idx, anime in enumerate(anime_list, start=1):
        mal_id = anime.get("mal_id")
        title = anime.get("title") or str(mal_id)

        logger.info("[%d/%d] レビュー取得中: %s (mal_id=%s)", idx, len(anime_list), title, mal_id)

        if not mal_id:
            logger.warning("  → mal_id が取得できませんでした。スキップします")
            continue

        reviews = client.fetch_reviews_for_anime(mal_id=mal_id, max_reviews=max_reviews_per_anime)
        logger.info("  → %d件のレビューを取得", len(reviews))

        record = build_anime_record(anime, reviews)
        results.append(record)

        # 進捗の途中保存（10件ごと）
        if idx % 10 == 0:
            _save_json(results, OUTPUT_FILE)
            logger.info("途中保存: %s (%d件)", OUTPUT_FILE, len(results))

    # ── Step 3: 最終保存 ──
    _save_json(results, OUTPUT_FILE)
    _save_summary(results)

    logger.info(
        "=== 完了: %d件のアニメデータを %s に保存しました ===",
        len(results), OUTPUT_FILE
    )


def _save_json(data: list[dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "metadata": {
                    "generated_at": datetime.utcnow().isoformat() + "Z",
                    "total_anime": len(data),
                    "source": "MyAnimeList via Jikan API v4",
                },
                "anime": data,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )


def _save_summary(data: list[dict]) -> None:
    total_reviews = sum(r["review_count"] for r in data)
    with_reviews = sum(1 for r in data if r["review_count"] > 0)
    logger.info(
        "サマリー: アニメ%d件 | レビューあり%d件 | 総レビュー数%d件",
        len(data),
        with_reviews,
        total_reviews,
    )


# ─────────────────────────────────────────
# エントリーポイント
# ─────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Jikan API (MyAnimeList) からアニメのレビュー情報を取得するスクリプト"
    )
    parser.add_argument(
        "--total-anime",
        type=int,
        default=100,
        help="取得するアニメ作品数 (デフォルト: 100)",
    )
    parser.add_argument(
        "--max-reviews",
        type=int,
        default=10,
        help="1作品あたりの最大レビュー取得数 (デフォルト: 10)",
    )
    args = parser.parse_args()

    scrape(total_anime=args.total_anime, max_reviews_per_anime=args.max_reviews)
