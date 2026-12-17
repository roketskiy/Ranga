//! Rolling cross-page dialogue memory and automatic book-wide katakana proper-noun glossary extraction.

use std::collections::BTreeMap;
use std::collections::HashSet;

use manga_core::BubbleKind;
use manga_core::GlossaryEntry;
use manga_core::PageDocument;

use crate::prompt::ChatMessage;
use crate::prompt::build_hymt_xml_batch_prompt;
use crate::prompt::format_hymt_xml_target_reply;

/// Maximum number of recent page turns kept in rolling multi-turn history.
const MAX_HISTORY_TURNS: usize = 2;

/// Maximum number of `Speech` bubbles recorded per page turn in rolling memory.
const MAX_TURN_BUBBLES: usize = 12;

/// Maximum number of automatically extracted proper-noun terms added to a book glossary.
const MAX_AUTO_GLOSSARY_TERMS: usize = 24;

/// Common katakana loanwords and manga slang excluded from automatic proper-noun locking.
const KATAKANA_STOPWORDS: &[&str] = &[
    "トイレ",
    "テレビ",
    "スマホ",
    "メール",
    "ゲーム",
    "クラス",
    "テスト",
    "ベッド",
    "ドア",
    "バス",
    "カメラ",
    "ホテル",
    "カフェ",
    "コーヒー",
    "ランチ",
    "ディナー",
    "プレゼント",
    "メッセージ",
    "ニュース",
    "チャンス",
    "ピンチ",
    "ショック",
    "ストレス",
    "ダメ",
    "マジ",
    "ヤバ",
    "オッケー",
    "ゴメン",
    "ホント",
    "バカ",
    "アホ",
    "キモ",
    "ウザ",
    "ゼロ",
    "プラス",
    "マイナス",
    "ページ",
    "シーン",
    "スタート",
    "ストップ",
    "ラスト",
    "トップ",
    "レベル",
    "ポイント",
    "タイプ",
    "サイズ",
    "スタイル",
    "イメージ",
    "バランス",
    "パターン",
    "システム",
    "データ",
    "リスト",
    "セット",
    "カット",
    "チェック",
    "クリア",
    "ミス",
    "アウト",
    "セーフ",
    "アップ",
    "ダウン",
    "パート",
    "メンバー",
    "チーム",
    "グループ",
    "リーダー",
    "ボス",
    "マスター",
    "バイト",
    "デート",
    "キス",
    "ハグ",
    "カップル",
    "ファン",
    "アイドル",
    "モデル",
    "スター",
    "ヒーロー",
    "ヒロイン",
    "ロボット",
    "マシン",
    "ネット",
    "サイト",
    "アプリ",
    "コミック",
    "コミックス",
    "ジャンプ",
    "メキシコ",
    "アメリカ",
    "イギリス",
    "フランス",
    "ドイツ",
    "イタリア",
    "スペイン",
    "ロシア",
    "ジャパン",
    "アニメ",
    "マンガ",
    "ドラマ",
    "ラジオ",
    "ビデオ",
    "バイク",
    "タクシー",
    "ビル",
    "ルーム",
    "ホーム",
    "ハウス",
    "スクール",
    "パーク",
    "ショップ",
    "スーパー",
    "コンビニ",
    "レストラン",
    "キッチン",
    "テーブル",
    "バッグ",
    "コート",
    "シャツ",
    "ドレス",
    "スカート",
    "ブーツ",
    "グラス",
    "ナイフ",
    "ギター",
    "ピアノ",
    "ダンス",
    "スポーツ",
    "サッカー",
    "テニス",
    "プール",
    "ビーチ",
    "パーティー",
    "イベント",
    "チケット",
    "アルバム",
    "カレンダー",
    "スケジュール",
    "アドバイス",
    "トラブル",
    "サプライズ",
    "テンション",
    "ムード",
    "ルール",
    "マナー",
    "サイン",
    "マーク",
    "カラー",
    "ピンク",
    "ブルー",
    "レッド",
    "ブラック",
    "ホワイト",
    "ゴールド",
    "シルバー",
];

/// Rolling cross-page translation state holding recent clean `Speech` turns and merged book glossary.
#[derive(Clone, Debug, Default)]
pub struct TranslationMemory {
    /// Recent `(ja_lines, zh_lines)` speech-only page snapshots (bounded to `MAX_HISTORY_TURNS`).
    speech_turns: Vec<(Vec<String>, Vec<String>)>,
    /// Merged glossary with user-supplied entries first and auto-extracted entries second.
    glossary: Vec<GlossaryEntry>,
}

impl TranslationMemory {
    /// Creates an empty rolling memory initialized with user-configured glossary entries.
    #[must_use]
    pub fn new(user_glossary: &[GlossaryEntry]) -> Self {
        Self {
            speech_turns: Vec::new(),
            glossary: user_glossary.to_vec(),
        }
    }

    /// Returns the active merged glossary (user entries first, then auto-extracted terms).
    #[must_use]
    pub fn glossary(&self) -> &[GlossaryEntry] {
        &self.glossary
    }

    /// Appends auto-extracted glossary entries without overriding any user-defined Japanese source term.
    pub fn extend_auto_glossary(&mut self, auto_entries: Vec<GlossaryEntry>) {
        let mut seen: HashSet<String> = self
            .glossary
            .iter()
            .map(|e| e.source_ja.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        for entry in auto_entries {
            let ja = entry.source_ja.trim().to_string();
            let zh = entry.target_zh.trim();
            if !ja.is_empty() && !zh.is_empty() && seen.insert(ja) {
                self.glossary.push(entry);
            }
        }
    }

    /// Records a completed page's clean `Speech` bubble pairs into the bounded rolling window.
    pub fn record_speech_page(&mut self, ja_lines: Vec<String>, zh_lines: Vec<String>) {
        if ja_lines.is_empty() || ja_lines.len() != zh_lines.len() {
            return;
        }
        let keep = ja_lines.len().min(MAX_TURN_BUBBLES);
        let start = ja_lines.len() - keep;
        self.speech_turns
            .push((ja_lines[start..].to_vec(), zh_lines[start..].to_vec()));
        if self.speech_turns.len() > MAX_HISTORY_TURNS {
            let drop_count = self.speech_turns.len() - MAX_HISTORY_TURNS;
            self.speech_turns.drain(0..drop_count);
        }
    }

    /// Renders recent page turns as official HY-MT `<source>` / `<target>` multi-turn chat messages.
    #[must_use]
    pub fn build_hymt_history_messages(&self, target_language: &str) -> Vec<ChatMessage> {
        let mut msgs = Vec::with_capacity(self.speech_turns.len() * 2);
        for (ja_lines, zh_lines) in &self.speech_turns {
            let user_prompt =
                build_hymt_xml_batch_prompt(ja_lines, &self.glossary, target_language);
            let assistant_reply = format_hymt_xml_target_reply(zh_lines);
            msgs.push(ChatMessage {
                role: "user".to_string(),
                content: user_prompt,
            });
            msgs.push(ChatMessage {
                role: "assistant".to_string(),
                content: assistant_reply,
            });
        }
        msgs
    }

    /// Renders a clean `Speech`-only bilingual summary string for remote JSON prompts.
    #[must_use]
    pub fn format_recent_summary(&self) -> Option<String> {
        if self.speech_turns.is_empty() {
            return None;
        }
        let mut lines = Vec::new();
        for (_ja_lines, zh_lines) in &self.speech_turns {
            for zh in zh_lines {
                let trimmed = zh.trim();
                if !trimmed.is_empty() {
                    lines.push(trimmed.to_string());
                }
            }
        }
        if lines.is_empty() {
            None
        } else {
            Some(lines.join("\n"))
        }
    }
}

/// Scans `pages` for recurring katakana proper-noun candidates in `Speech` bubbles.
///
/// Only terms appearing at least twice across the book and absent from `user_glossary` are returned,
/// sorted by frequency descending and capped at `MAX_AUTO_GLOSSARY_TERMS`.
#[must_use]
pub fn extract_katakana_candidates(
    pages: &[PageDocument],
    user_glossary: &[GlossaryEntry],
) -> Vec<String> {
    let stopwords: HashSet<&str> = KATAKANA_STOPWORDS.iter().copied().collect();
    let user_terms: HashSet<&str> = user_glossary
        .iter()
        .map(|e| e.source_ja.trim())
        .filter(|s| !s.is_empty())
        .collect();

    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for page in pages {
        for bubble in &page.bubbles {
            if bubble.kind != BubbleKind::Speech || bubble.should_preserve_original() {
                continue;
            }
            for token in scan_katakana_spans(&bubble.source_ja) {
                if stopwords.contains(token.as_str()) || user_terms.contains(token.as_str()) {
                    continue;
                }
                *counts.entry(token).or_insert(0) += 1;
            }
        }
    }

    let mut ranked: Vec<(String, usize)> = counts
        .into_iter()
        .filter(|(_, count)| *count >= 2)
        .collect();
    ranked.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| b.0.chars().count().cmp(&a.0.chars().count()))
            .then_with(|| a.0.cmp(&b.0))
    });

    let mut selected: Vec<String> = Vec::new();
    for (term, _) in ranked {
        // Avoid adding a shorter fragment if a longer selected compound already embeds it identically.
        if selected.iter().any(|existing| existing.contains(&term)) {
            continue;
        }
        selected.push(term);
        if selected.len() >= MAX_AUTO_GLOSSARY_TERMS {
            break;
        }
    }
    selected
}

fn scan_katakana_spans(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if is_katakana_term_char(ch) {
            current.push(ch);
        } else if !current.is_empty() {
            push_cleaned_span(&current, &mut out);
            current.clear();
        }
    }
    if !current.is_empty() {
        push_cleaned_span(&current, &mut out);
    }
    out
}

fn push_cleaned_span(raw: &str, out: &mut Vec<String>) {
    let trimmed = raw.trim_matches(['・', 'ー', 'ッ']);
    let char_len = trimmed.chars().count();
    if !(2..=12).contains(&char_len) {
        return;
    }
    let letter_count = trimmed
        .chars()
        .filter(|&c| ('\u{30A1}'..='\u{30F6}').contains(&c))
        .count();
    if letter_count < 2 {
        return;
    }
    // Reject purely repeated vocalizations such as `アアア` or `ハハハ`.
    let mut chars = trimmed.chars();
    if let Some(first) = chars.next()
        && chars.all(|c| c == first || c == 'ー')
    {
        return;
    }
    out.push(trimmed.to_string());
}

fn is_katakana_term_char(ch: char) -> bool {
    ('\u{30A1}'..='\u{30F6}').contains(&ch) || ch == 'ー' || ch == '・'
}
