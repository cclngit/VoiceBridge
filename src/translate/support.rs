//! What each model can hear and write, so the interfaces can warn before a user
//! picks a combination that cannot work.
//!
//! | Mode (engine)                     | Speech it understands | Output                              |
//! |-----------------------------------|-----------------------|-------------------------------------|
//! | Temps réel (Kyutai STT 1B)        | French, English       | text, word by word                  |
//! | Haute précision (Whisper)         | 99 languages          | text, per sentence                  |
//! | Traduction simultanée (Hibiki)    | French only           | English speech translation, live    |
//! | Text translation (MADLAD-400)     | any text              | ~400 languages, per sentence        |
//! | Text translation (local LLM)      | any text              | depends on the model                |

use crate::stt::models::{ENGINE_HIBIKI, ENGINE_KYUTAI, ENGINE_REMOTE};
#[cfg(test)]
use crate::stt::models::ENGINE_WHISPER;
use crate::translate::engine::{ENGINE_LOCAL_LLM, ENGINE_MADLAD, ENGINE_OFF};

/// Primary language tag ("pt-BR" -> "pt").
fn primary(code: &str) -> String {
    code.trim().to_ascii_lowercase().split(['-', '_']).next().unwrap_or_default().to_string()
}

/// Spoken languages a speech engine understands; `None` means "almost all".
pub fn speech_languages(engine: &str) -> Option<&'static [&'static str]> {
    match engine {
        ENGINE_KYUTAI => Some(&["fr", "en"]),
        ENGINE_HIBIKI => Some(&["fr"]),
        _ => None,
    }
}

/// Whether `engine` understands speech in `lang` ("auto" always passes).
pub fn understands(engine: &str, lang: &str) -> bool {
    let lang = primary(lang);
    if lang == "auto" || lang.is_empty() {
        return true;
    }
    match speech_languages(engine) {
        Some(list) => list.contains(&lang.as_str()),
        None => true,
    }
}

/// Target languages offered in the interface. All of them are MADLAD-400 tags
/// (`<2xx>` tokens) and are understood by Whisper as spoken languages.
pub const OFFERED_LANGUAGES: &[(&str, &str)] = &[
    ("fr", "Français"),
    ("en", "Anglais"),
    ("es", "Espagnol"),
    ("de", "Allemand"),
    ("it", "Italien"),
    ("pt", "Portugais"),
    ("nl", "Néerlandais"),
    ("pl", "Polonais"),
    ("ru", "Russe"),
    ("uk", "Ukrainien"),
    ("tr", "Turc"),
    ("ar", "Arabe"),
    ("hi", "Hindi"),
    ("ja", "Japonais"),
    ("ko", "Coréen"),
    ("zh", "Chinois"),
    ("vi", "Vietnamien"),
    ("id", "Indonésien"),
    ("sv", "Suédois"),
    ("el", "Grec"),
    ("cs", "Tchèque"),
    ("ro", "Roumain"),
];

/// French name of a language code, for messages.
pub fn language_name_fr(code: &str) -> String {
    let p = primary(code);
    if p == "auto" {
        return "détection automatique".to_string();
    }
    OFFERED_LANGUAGES
        .iter()
        .find(|(c, _)| *c == p)
        .map(|(_, n)| n.to_lowercase())
        .unwrap_or_else(|| p.to_uppercase())
}

/// Whether MADLAD-400 can write `lang`. Every language offered in the interface is
/// a MADLAD tag; other codes are checked against the model's tokenizer at run time.
pub fn madlad_offers(lang: &str) -> bool {
    let p = primary(lang);
    OFFERED_LANGUAGES.iter().any(|(c, _)| *c == p)
}

/// Note shown while Hibiki is active, or None when the settings suit it.
pub fn hibiki_note(source: &str, target: &str) -> Option<String> {
    if !understands(ENGINE_HIBIKI, source) {
        return Some(format!(
            "Traduction simultanée ne comprend que le français (langue choisie : {}). Parlez français ou passez en Haute précision.",
            language_name_fr(source)
        ));
    }
    if primary(target) != "en" {
        return Some(format!(
            "Traduction simultanée traduit en anglais, puis MADLAD traduit l'anglais en {} à la fin de chaque phrase.",
            language_name_fr(target)
        ));
    }
    None
}

/// Short description of a listening mode, for the interface.
pub fn mode_summary(engine: &str) -> &'static str {
    match engine {
        ENGINE_KYUTAI => {
            "Temps réel comprend le français et l'anglais. Le texte s'affiche mot à mot ; la traduction arrive à la fin de chaque phrase."
        }
        ENGINE_HIBIKI => {
            "Traduction simultanée comprend le français et traduit en anglais pendant que vous parlez. Vers une autre langue, une seconde traduction est ajoutée."
        }
        ENGINE_REMOTE => "Serveur local : les langues dépendent du modèle installé sur le serveur.",
        _ => {
            "Haute précision comprend 99 langues. Le texte et la traduction s'affichent à la fin de chaque phrase."
        }
    }
}

/// Problems with the current combination of mode, languages and translation engine.
pub fn warnings(engine: &str, source: &str, target: &str, translation_engine: &str) -> Vec<String> {
    let mut out = Vec::new();
    if engine == ENGINE_HIBIKI {
        if let Some(note) = hibiki_note(source, target) {
            out.push(note);
        }
        if primary(target) != "en" && translation_engine == ENGINE_OFF {
            out.push("La traduction de texte est désactivée : le texte restera en anglais.".to_string());
        }
        return out;
    }
    if !understands(engine, source) {
        out.push(format!(
            "Temps réel ne comprend pas le {}. Choisissez Haute précision pour cette langue.",
            language_name_fr(source)
        ));
    }
    if engine == ENGINE_KYUTAI && primary(source) == "auto" {
        out.push(
            "Avec Temps réel, choisissez « Français » ou « Anglais » plutôt que la détection automatique : la traduction sera plus fiable."
                .to_string(),
        );
    }
    let same = primary(source) == primary(target);
    if translation_engine == ENGINE_OFF && !same {
        out.push("La traduction est désactivée : le texte reste dans la langue parlée.".to_string());
    }
    if translation_engine == ENGINE_MADLAD && !madlad_offers(target) {
        out.push(format!("MADLAD ne connaît peut-être pas la langue « {} ».", target));
    }
    if translation_engine == ENGINE_LOCAL_LLM {
        out.push("LLM local : la qualité dépend du modèle chargé dans LM Studio ou Ollama.".to_string());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kyutai_understands_only_french_and_english() {
        assert!(understands(ENGINE_KYUTAI, "fr"));
        assert!(understands(ENGINE_KYUTAI, "EN-us"));
        assert!(understands(ENGINE_KYUTAI, "auto"));
        assert!(!understands(ENGINE_KYUTAI, "es"));
        assert!(!understands(ENGINE_KYUTAI, "ja"));
    }

    #[test]
    fn whisper_understands_every_offered_language() {
        for (code, _) in OFFERED_LANGUAGES {
            assert!(understands(ENGINE_WHISPER, code), "{code}");
        }
    }

    #[test]
    fn hibiki_is_french_to_english() {
        assert_eq!(hibiki_note("fr", "en"), None);
        assert_eq!(hibiki_note("auto", "en-GB"), None);
        assert!(hibiki_note("es", "en").unwrap().contains("français"));
        assert!(hibiki_note("fr", "de").unwrap().contains("allemand"));
    }

    #[test]
    fn every_offered_language_is_a_madlad_target() {
        for (code, _) in OFFERED_LANGUAGES {
            assert!(madlad_offers(code), "{code}");
        }
        assert!(madlad_offers("pt-BR"));
        assert!(!madlad_offers("xx"));
    }

    #[test]
    fn warnings_point_out_impossible_combinations() {
        assert!(warnings(ENGINE_WHISPER, "ja", "fr", ENGINE_MADLAD).is_empty());
        assert!(warnings(ENGINE_KYUTAI, "fr", "es", ENGINE_MADLAD).is_empty());
        let w = warnings(ENGINE_KYUTAI, "es", "en", ENGINE_MADLAD);
        assert!(w.iter().any(|m| m.contains("espagnol")), "{w:?}");
        let w = warnings(ENGINE_HIBIKI, "fr", "de", ENGINE_OFF);
        assert_eq!(w.len(), 2, "{w:?}");
        let w = warnings(ENGINE_WHISPER, "fr", "en", ENGINE_OFF);
        assert!(w.iter().any(|m| m.contains("désactivée")), "{w:?}");
        assert!(warnings(ENGINE_WHISPER, "fr", "fr", ENGINE_OFF).is_empty());
    }

    #[test]
    fn language_names_are_french() {
        assert_eq!(language_name_fr("de"), "allemand");
        assert_eq!(language_name_fr("auto"), "détection automatique");
        assert_eq!(language_name_fr("xx"), "XX");
    }
}
