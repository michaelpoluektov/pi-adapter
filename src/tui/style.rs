//! Lean in-tree styled-text primitives, Unicode 16.0.0 display-width tables,
//! UTF-8-safe grapheme/line wrapping, and minimal ANSI SGR encoding.

use std::borrow::Cow;
use std::fmt::Write as _;
use std::ops::{BitOr, BitOrAssign};

use crate::util::{needs_tui_sanitize, sanitize_for_tui_cow};

// ---------------------------------------------------------------------------
// Core Styled-Text Types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Color {
    #[default]
    Reset,
    Black,
    Red,
    Green,
    Yellow,
    Blue,
    Magenta,
    Cyan,
    Gray,
    DarkGray,
    LightRed,
    LightGreen,
    LightYellow,
    LightBlue,
    LightMagenta,
    LightCyan,
    White,
    Indexed(u8),
    Rgb(u8, u8, u8),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Modifier(u8);

impl Modifier {
    pub const EMPTY: Self = Self(0);
    pub const BOLD: Self = Self(1 << 0);
    pub const DIM: Self = Self(1 << 1);
    pub const ITALIC: Self = Self(1 << 2);
    pub const UNDERLINED: Self = Self(1 << 3);
    pub const REVERSED: Self = Self(1 << 4);
    pub const CROSSED_OUT: Self = Self(1 << 5);

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    #[inline]
    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    #[inline]
    pub fn remove(&mut self, other: Self) {
        self.0 &= !other.0;
    }
}

impl BitOr for Modifier {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for Modifier {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Style {
    pub fg: Option<Color>,
    pub bg: Option<Color>,
    pub add_modifier: Modifier,
    pub sub_modifier: Modifier,
}

impl Style {
    #[inline]
    pub const fn new() -> Self {
        Self {
            fg: None,
            bg: None,
            add_modifier: Modifier::EMPTY,
            sub_modifier: Modifier::EMPTY,
        }
    }

    #[inline]
    pub const fn fg(mut self, color: Color) -> Self {
        self.fg = Some(color);
        self
    }

    #[inline]
    pub const fn bg(mut self, color: Color) -> Self {
        self.bg = Some(color);
        self
    }

    #[inline]
    pub const fn add_modifier(mut self, m: Modifier) -> Self {
        self.sub_modifier = self.sub_modifier.difference(m);
        self.add_modifier = self.add_modifier.union(m);
        self
    }

    #[inline]
    pub const fn remove_modifier(mut self, m: Modifier) -> Self {
        self.add_modifier = self.add_modifier.difference(m);
        self.sub_modifier = self.sub_modifier.union(m);
        self
    }

    #[inline]
    pub const fn bold(self) -> Self {
        self.add_modifier(Modifier::BOLD)
    }

    #[inline]
    pub const fn dim(self) -> Self {
        self.add_modifier(Modifier::DIM)
    }

    #[inline]
    pub const fn italic(self) -> Self {
        self.add_modifier(Modifier::ITALIC)
    }

    #[inline]
    pub const fn underlined(self) -> Self {
        self.add_modifier(Modifier::UNDERLINED)
    }

    #[inline]
    pub const fn reversed(self) -> Self {
        self.add_modifier(Modifier::REVERSED)
    }

    #[inline]
    pub const fn patch(mut self, other: Self) -> Self {
        if other.fg.is_some() {
            self.fg = other.fg;
        }
        if other.bg.is_some() {
            self.bg = other.bg;
        }
        self.add_modifier = self
            .add_modifier
            .difference(other.sub_modifier)
            .union(other.add_modifier);
        self.sub_modifier = self
            .sub_modifier
            .difference(other.add_modifier)
            .union(other.sub_modifier);
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Span<'a> {
    pub content: Cow<'a, str>,
    pub style: Style,
}

impl<'a> Span<'a> {
    #[inline]
    pub fn raw<T: Into<Cow<'a, str>>>(content: T) -> Self {
        Self {
            content: content.into(),
            style: Style::default(),
        }
    }

    #[inline]
    pub fn styled<T: Into<Cow<'a, str>>>(content: T, style: Style) -> Self {
        Self {
            content: content.into(),
            style,
        }
    }

    #[inline]
    pub fn width(&self) -> usize {
        str_display_width(&self.content)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Line<'a> {
    pub spans: Vec<Span<'a>>,
    pub style: Style,
}

impl<'a> Line<'a> {
    #[inline]
    pub fn styled<T: Into<Cow<'a, str>>>(content: T, style: Style) -> Self {
        Self {
            spans: vec![Span::styled(content, style)],
            style: Style::default(),
        }
    }

    #[inline]
    pub fn style(mut self, style: Style) -> Self {
        self.style = style;
        self
    }

    #[inline]
    pub fn width(&self) -> usize {
        self.spans.iter().map(Span::width).sum()
    }

    pub fn plain_text(&self) -> String {
        let cap: usize = self.spans.iter().map(|s| s.content.len()).sum();
        let mut out = String::with_capacity(cap);
        for sp in &self.spans {
            out.push_str(&sp.content);
        }
        out
    }
}

impl<'a> From<Vec<Span<'a>>> for Line<'a> {
    #[inline]
    fn from(spans: Vec<Span<'a>>) -> Self {
        Self {
            spans,
            style: Style::default(),
        }
    }
}

impl<'a> From<Span<'a>> for Line<'a> {
    #[inline]
    fn from(span: Span<'a>) -> Self {
        Self {
            spans: vec![span],
            style: Style::default(),
        }
    }
}

impl<'a> From<&'a str> for Line<'a> {
    #[inline]
    fn from(s: &'a str) -> Self {
        if s.is_empty() {
            Self::default()
        } else {
            Self::from(Span::raw(s))
        }
    }
}

impl From<String> for Line<'static> {
    #[inline]
    fn from(s: String) -> Self {
        if s.is_empty() {
            Self::default()
        } else {
            Self::from(Span::raw(s))
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Text<'a> {
    pub lines: Vec<Line<'a>>,
}

impl<'a> From<Vec<Line<'a>>> for Text<'a> {
    #[inline]
    fn from(lines: Vec<Line<'a>>) -> Self {
        Self { lines }
    }
}

// ---------------------------------------------------------------------------
// Unicode 16.0.0 Display Width & Grapheme Clustering
// ---------------------------------------------------------------------------

/// Sorted, disjoint Unicode 16.0.0 zero-width codepoint ranges:
/// General_Category in {Mn, Me, Cf} (excluding U+00AD soft hyphen) plus
/// Hangul Jamo medial/trailing vowels and consonants (U+1160..=U+11FF, U+D7B0..=U+D7FF).
const ZERO_WIDTH_RANGES: &[(u32, u32)] = &[
    (0x0300, 0x036F), (0x0483, 0x0489), (0x0591, 0x05BD), (0x05BF, 0x05BF),
    (0x05C1, 0x05C2), (0x05C4, 0x05C5), (0x05C7, 0x05C7), (0x0600, 0x0605),
    (0x0610, 0x061A), (0x061C, 0x061C), (0x064B, 0x065F), (0x0670, 0x0670),
    (0x06D6, 0x06DD), (0x06DF, 0x06E4), (0x06E7, 0x06E8), (0x06EA, 0x06ED),
    (0x070F, 0x070F), (0x0711, 0x0711), (0x0730, 0x074A), (0x07A6, 0x07B0),
    (0x07EB, 0x07F3), (0x07FD, 0x07FD), (0x0816, 0x0819), (0x081B, 0x0823),
    (0x0825, 0x0827), (0x0829, 0x082D), (0x0859, 0x085B), (0x0890, 0x0891),
    (0x0897, 0x089F), (0x08CA, 0x0902), (0x093A, 0x093A), (0x093C, 0x093C),
    (0x0941, 0x0948), (0x094D, 0x094D), (0x0951, 0x0957), (0x0962, 0x0963),
    (0x0981, 0x0981), (0x09BC, 0x09BC), (0x09C1, 0x09C4), (0x09CD, 0x09CD),
    (0x09E2, 0x09E3), (0x09FE, 0x09FE), (0x0A01, 0x0A02), (0x0A3C, 0x0A3C),
    (0x0A41, 0x0A42), (0x0A47, 0x0A48), (0x0A4B, 0x0A4D), (0x0A51, 0x0A51),
    (0x0A70, 0x0A71), (0x0A75, 0x0A75), (0x0A81, 0x0A82), (0x0ABC, 0x0ABC),
    (0x0AC1, 0x0AC5), (0x0AC7, 0x0AC8), (0x0ACD, 0x0ACD), (0x0AE2, 0x0AE3),
    (0x0AFA, 0x0AFF), (0x0B01, 0x0B01), (0x0B3C, 0x0B3C), (0x0B3F, 0x0B3F),
    (0x0B41, 0x0B44), (0x0B4D, 0x0B4D), (0x0B55, 0x0B56), (0x0B62, 0x0B63),
    (0x0B82, 0x0B82), (0x0BC0, 0x0BC0), (0x0BCD, 0x0BCD), (0x0C00, 0x0C00),
    (0x0C04, 0x0C04), (0x0C3C, 0x0C3C), (0x0C3E, 0x0C40), (0x0C46, 0x0C48),
    (0x0C4A, 0x0C4D), (0x0C55, 0x0C56), (0x0C62, 0x0C63), (0x0C81, 0x0C81),
    (0x0CBC, 0x0CBC), (0x0CBF, 0x0CBF), (0x0CC6, 0x0CC6), (0x0CCC, 0x0CCD),
    (0x0CE2, 0x0CE3), (0x0D00, 0x0D01), (0x0D3B, 0x0D3C), (0x0D41, 0x0D44),
    (0x0D4D, 0x0D4D), (0x0D62, 0x0D63), (0x0D81, 0x0D81), (0x0DCA, 0x0DCA),
    (0x0DD2, 0x0DD4), (0x0DD6, 0x0DD6), (0x0E31, 0x0E31), (0x0E34, 0x0E3A),
    (0x0E47, 0x0E4E), (0x0EB1, 0x0EB1), (0x0EB4, 0x0EBC), (0x0EC8, 0x0ECE),
    (0x0F18, 0x0F19), (0x0F35, 0x0F35), (0x0F37, 0x0F37), (0x0F39, 0x0F39),
    (0x0F71, 0x0F7E), (0x0F80, 0x0F84), (0x0F86, 0x0F87), (0x0F8D, 0x0F97),
    (0x0F99, 0x0FBC), (0x0FC6, 0x0FC6), (0x102D, 0x1030), (0x1032, 0x1037),
    (0x1039, 0x103A), (0x103D, 0x103E), (0x1058, 0x1059), (0x105E, 0x1060),
    (0x1071, 0x1074), (0x1082, 0x1082), (0x1085, 0x1086), (0x108D, 0x108D),
    (0x109D, 0x109D), (0x1160, 0x11FF), (0x135D, 0x135F), (0x1712, 0x1714),
    (0x1732, 0x1733), (0x1752, 0x1753), (0x1772, 0x1773), (0x17B4, 0x17B5),
    (0x17B7, 0x17BD), (0x17C6, 0x17C6), (0x17C9, 0x17D3), (0x17DD, 0x17DD),
    (0x180B, 0x180F), (0x1885, 0x1886), (0x18A9, 0x18A9), (0x1920, 0x1922),
    (0x1927, 0x1928), (0x1932, 0x1932), (0x1939, 0x193B), (0x1A17, 0x1A18),
    (0x1A1B, 0x1A1B), (0x1A56, 0x1A56), (0x1A58, 0x1A5E), (0x1A60, 0x1A60),
    (0x1A62, 0x1A62), (0x1A65, 0x1A6C), (0x1A73, 0x1A7C), (0x1A7F, 0x1A7F),
    (0x1AB0, 0x1ACE), (0x1B00, 0x1B03), (0x1B34, 0x1B34), (0x1B36, 0x1B3A),
    (0x1B3C, 0x1B3C), (0x1B42, 0x1B42), (0x1B6B, 0x1B73), (0x1B80, 0x1B81),
    (0x1BA2, 0x1BA5), (0x1BA8, 0x1BA9), (0x1BAB, 0x1BAD), (0x1BE6, 0x1BE6),
    (0x1BE8, 0x1BE9), (0x1BED, 0x1BED), (0x1BEF, 0x1BF1), (0x1C2C, 0x1C33),
    (0x1C36, 0x1C37), (0x1CD0, 0x1CD2), (0x1CD4, 0x1CE0), (0x1CE2, 0x1CE8),
    (0x1CED, 0x1CED), (0x1CF4, 0x1CF4), (0x1CF8, 0x1CF9), (0x1DC0, 0x1DFF),
    (0x200B, 0x200F), (0x202A, 0x202E), (0x2060, 0x2064), (0x2066, 0x206F),
    (0x20D0, 0x20F0), (0x2CEF, 0x2CF1), (0x2D7F, 0x2D7F), (0x2DE0, 0x2DFF),
    (0x302A, 0x302D), (0x3099, 0x309A), (0xA66F, 0xA672), (0xA674, 0xA67D),
    (0xA69E, 0xA69F), (0xA6F0, 0xA6F1), (0xA802, 0xA802), (0xA806, 0xA806),
    (0xA80B, 0xA80B), (0xA825, 0xA826), (0xA82C, 0xA82C), (0xA8C4, 0xA8C5),
    (0xA8E0, 0xA8F1), (0xA8FF, 0xA8FF), (0xA926, 0xA92D), (0xA947, 0xA951),
    (0xA980, 0xA982), (0xA9B3, 0xA9B3), (0xA9B6, 0xA9B9), (0xA9BC, 0xA9BD),
    (0xA9E5, 0xA9E5), (0xAA29, 0xAA2E), (0xAA31, 0xAA32), (0xAA35, 0xAA36),
    (0xAA43, 0xAA43), (0xAA4C, 0xAA4C), (0xAA7C, 0xAA7C), (0xAAB0, 0xAAB0),
    (0xAAB2, 0xAAB4), (0xAAB7, 0xAAB8), (0xAABE, 0xAABF), (0xAAC1, 0xAAC1),
    (0xAAEC, 0xAAED), (0xAAF6, 0xAAF6), (0xABE5, 0xABE5), (0xABE8, 0xABE8),
    (0xABED, 0xABED), (0xD7B0, 0xD7FF), (0xFB1E, 0xFB1E), (0xFE00, 0xFE0F),
    (0xFE20, 0xFE2F), (0xFEFF, 0xFEFF), (0xFFF9, 0xFFFB), (0x101FD, 0x101FD),
    (0x102E0, 0x102E0), (0x10376, 0x1037A), (0x10A01, 0x10A03), (0x10A05, 0x10A06),
    (0x10A0C, 0x10A0F), (0x10A38, 0x10A3A), (0x10A3F, 0x10A3F), (0x10AE5, 0x10AE6),
    (0x10D24, 0x10D27), (0x10D69, 0x10D6D), (0x10EAB, 0x10EAC), (0x10EFC, 0x10EFF),
    (0x10F46, 0x10F50), (0x10F82, 0x10F85), (0x11001, 0x11001), (0x11038, 0x11046),
    (0x11070, 0x11070), (0x11073, 0x11074), (0x1107F, 0x11081), (0x110B3, 0x110B6),
    (0x110B9, 0x110BA), (0x110BD, 0x110BD), (0x110C2, 0x110C2), (0x110CD, 0x110CD),
    (0x11100, 0x11102), (0x11127, 0x1112B), (0x1112D, 0x11134), (0x11173, 0x11173),
    (0x11180, 0x11181), (0x111B6, 0x111BE), (0x111C9, 0x111CC), (0x111CF, 0x111CF),
    (0x1122F, 0x11231), (0x11234, 0x11234), (0x11236, 0x11237), (0x1123E, 0x1123E),
    (0x11241, 0x11241), (0x112DF, 0x112DF), (0x112E3, 0x112EA), (0x11300, 0x11301),
    (0x1133B, 0x1133C), (0x11340, 0x11340), (0x11366, 0x1136C), (0x11370, 0x11374),
    (0x113BB, 0x113C0), (0x113CE, 0x113CE), (0x113D0, 0x113D0), (0x113D2, 0x113D2),
    (0x113E1, 0x113E2), (0x11438, 0x1143F), (0x11442, 0x11444), (0x11446, 0x11446),
    (0x1145E, 0x1145E), (0x114B3, 0x114B8), (0x114BA, 0x114BA), (0x114BF, 0x114C0),
    (0x114C2, 0x114C3), (0x115B2, 0x115B5), (0x115BC, 0x115BD), (0x115BF, 0x115C0),
    (0x115DC, 0x115DD), (0x11633, 0x1163A), (0x1163D, 0x1163D), (0x1163F, 0x11640),
    (0x116AB, 0x116AB), (0x116AD, 0x116AD), (0x116B0, 0x116B5), (0x116B7, 0x116B7),
    (0x1171D, 0x1171D), (0x1171F, 0x1171F), (0x11722, 0x11725), (0x11727, 0x1172B),
    (0x1182F, 0x11837), (0x11839, 0x1183A), (0x1193B, 0x1193C), (0x1193E, 0x1193E),
    (0x11943, 0x11943), (0x119D4, 0x119D7), (0x119DA, 0x119DB), (0x119E0, 0x119E0),
    (0x11A01, 0x11A0A), (0x11A33, 0x11A38), (0x11A3B, 0x11A3E), (0x11A47, 0x11A47),
    (0x11A51, 0x11A56), (0x11A59, 0x11A5B), (0x11A8A, 0x11A96), (0x11A98, 0x11A99),
    (0x11C30, 0x11C36), (0x11C38, 0x11C3D), (0x11C3F, 0x11C3F), (0x11C92, 0x11CA7),
    (0x11CAA, 0x11CB0), (0x11CB2, 0x11CB3), (0x11CB5, 0x11CB6), (0x11D31, 0x11D36),
    (0x11D3A, 0x11D3A), (0x11D3C, 0x11D3D), (0x11D3F, 0x11D45), (0x11D47, 0x11D47),
    (0x11D90, 0x11D91), (0x11D95, 0x11D95), (0x11D97, 0x11D97), (0x11EF3, 0x11EF4),
    (0x11F00, 0x11F01), (0x11F36, 0x11F3A), (0x11F40, 0x11F40), (0x11F42, 0x11F42),
    (0x11F5A, 0x11F5A), (0x13430, 0x13440), (0x13447, 0x13455), (0x1611E, 0x16129),
    (0x1612D, 0x1612F), (0x16AF0, 0x16AF4), (0x16B30, 0x16B36), (0x16F4F, 0x16F4F),
    (0x16F8F, 0x16F92), (0x16FE4, 0x16FE4), (0x1BC9D, 0x1BC9E), (0x1BCA0, 0x1BCA3),
    (0x1CF00, 0x1CF2D), (0x1CF30, 0x1CF46), (0x1D167, 0x1D169), (0x1D173, 0x1D182),
    (0x1D185, 0x1D18B), (0x1D1AA, 0x1D1AD), (0x1D242, 0x1D244), (0x1DA00, 0x1DA36),
    (0x1DA3B, 0x1DA6C), (0x1DA75, 0x1DA75), (0x1DA84, 0x1DA84), (0x1DA9B, 0x1DA9F),
    (0x1DAA1, 0x1DAAF), (0x1E000, 0x1E006), (0x1E008, 0x1E018), (0x1E01B, 0x1E021),
    (0x1E023, 0x1E024), (0x1E026, 0x1E02A), (0x1E08F, 0x1E08F), (0x1E130, 0x1E136),
    (0x1E2AE, 0x1E2AE), (0x1E2EC, 0x1E2EF), (0x1E4EC, 0x1E4EF), (0x1E5EE, 0x1E5EF),
    (0x1E8D0, 0x1E8D6), (0x1E944, 0x1E94A), (0xE0001, 0xE0001), (0xE0020, 0xE007F),
    (0xE0100, 0xE01EF),
];

/// Sorted, disjoint Unicode 16.0.0 East_Asian_Width in {W, F} codepoint ranges
/// (excluding zero-width ranges).
const WIDE_RANGES: &[(u32, u32)] = &[
    (0x1100, 0x115F), (0x231A, 0x231B), (0x2329, 0x232A), (0x23E9, 0x23EC),
    (0x23F0, 0x23F0), (0x23F3, 0x23F3), (0x25FD, 0x25FE), (0x2614, 0x2615),
    (0x2630, 0x2637), (0x2648, 0x2653), (0x267F, 0x267F), (0x268A, 0x268F),
    (0x2693, 0x2693), (0x26A1, 0x26A1), (0x26AA, 0x26AB), (0x26BD, 0x26BE),
    (0x26C4, 0x26C5), (0x26CE, 0x26CE), (0x26D4, 0x26D4), (0x26EA, 0x26EA),
    (0x26F2, 0x26F3), (0x26F5, 0x26F5), (0x26FA, 0x26FA), (0x26FD, 0x26FD),
    (0x2705, 0x2705), (0x270A, 0x270B), (0x2728, 0x2728), (0x274C, 0x274C),
    (0x274E, 0x274E), (0x2753, 0x2755), (0x2757, 0x2757), (0x2795, 0x2797),
    (0x27B0, 0x27B0), (0x27BF, 0x27BF), (0x2B1B, 0x2B1C), (0x2B50, 0x2B50),
    (0x2B55, 0x2B55), (0x2E80, 0x2E99), (0x2E9B, 0x2EF3), (0x2F00, 0x2FD5),
    (0x2FF0, 0x3029), (0x302E, 0x303E), (0x3041, 0x3096), (0x309B, 0x30FF),
    (0x3105, 0x312F), (0x3131, 0x318E), (0x3190, 0x31E5), (0x31EF, 0x321E),
    (0x3220, 0x3247), (0x3250, 0xA48C), (0xA490, 0xA4C6), (0xA960, 0xA97C),
    (0xAC00, 0xD7A3), (0xF900, 0xFAFF), (0xFE10, 0xFE19), (0xFE30, 0xFE52),
    (0xFE54, 0xFE66), (0xFE68, 0xFE6B), (0xFF01, 0xFF60), (0xFFE0, 0xFFE6),
    (0x16FE0, 0x16FE3), (0x16FF0, 0x16FF1), (0x17000, 0x187F7), (0x18800, 0x18CD5),
    (0x18CFF, 0x18D08), (0x1AFF0, 0x1AFF3), (0x1AFF5, 0x1AFFB), (0x1AFFD, 0x1AFFE),
    (0x1B000, 0x1B122), (0x1B132, 0x1B132), (0x1B150, 0x1B152), (0x1B155, 0x1B155),
    (0x1B164, 0x1B167), (0x1B170, 0x1B2FB), (0x1D300, 0x1D356), (0x1D360, 0x1D376),
    (0x1F004, 0x1F004), (0x1F0CF, 0x1F0CF), (0x1F18E, 0x1F18E), (0x1F191, 0x1F19A),
    (0x1F200, 0x1F202), (0x1F210, 0x1F23B), (0x1F240, 0x1F248), (0x1F250, 0x1F251),
    (0x1F260, 0x1F265), (0x1F300, 0x1F320), (0x1F32D, 0x1F335), (0x1F337, 0x1F37C),
    (0x1F37E, 0x1F393), (0x1F3A0, 0x1F3CA), (0x1F3CF, 0x1F3D3), (0x1F3E0, 0x1F3F0),
    (0x1F3F4, 0x1F3F4), (0x1F3F8, 0x1F43E), (0x1F440, 0x1F440), (0x1F442, 0x1F4FC),
    (0x1F4FF, 0x1F53D), (0x1F54B, 0x1F54E), (0x1F550, 0x1F567), (0x1F57A, 0x1F57A),
    (0x1F595, 0x1F596), (0x1F5A4, 0x1F5A4), (0x1F5FB, 0x1F64F), (0x1F680, 0x1F6C5),
    (0x1F6CC, 0x1F6CC), (0x1F6D0, 0x1F6D2), (0x1F6D5, 0x1F6D7), (0x1F6DC, 0x1F6DF),
    (0x1F6EB, 0x1F6EC), (0x1F6F4, 0x1F6FC), (0x1F7E0, 0x1F7EB), (0x1F7F0, 0x1F7F0),
    (0x1F90C, 0x1F93A), (0x1F93C, 0x1F945), (0x1F947, 0x1F9FF), (0x1FA70, 0x1FA7C),
    (0x1FA80, 0x1FA89), (0x1FA8F, 0x1FAC6), (0x1FACE, 0x1FADC), (0x1FADF, 0x1FAE9),
    (0x1FAF0, 0x1FAF8), (0x20000, 0x2FFFD), (0x30000, 0x3FFFD),
];

#[inline]
fn in_ranges(cp: u32, table: &[(u32, u32)]) -> bool {
    table
        .binary_search_by(|&(lo, hi)| {
            if cp < lo {
                std::cmp::Ordering::Greater
            } else if cp > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

#[inline]
fn is_zero_width_cp(cp: u32) -> bool {
    cp >= 0x0300 && in_ranges(cp, ZERO_WIDTH_RANGES)
}

#[inline]
fn is_wide_cp(cp: u32) -> bool {
    cp >= 0x1100 && in_ranges(cp, WIDE_RANGES)
}

#[inline]
fn is_regional_indicator(cp: u32) -> bool {
    (0x1F1E6..=0x1F1FF).contains(&cp)
}

#[inline]
fn is_skin_tone_modifier(cp: u32) -> bool {
    (0x1F3FB..=0x1F3FF).contains(&cp)
}

#[inline]
fn is_grapheme_extender(c: char) -> bool {
    let cp = c as u32;
    is_skin_tone_modifier(cp) || is_zero_width_cp(cp)
}

/// Terminal display cell width (0, 1, or 2) of a single Unicode scalar value.
#[inline]
pub fn char_display_width(c: char) -> usize {
    let cp = c as u32;
    if cp < 0x20 || (0x7F..=0x9F).contains(&cp) {
        return 0;
    }
    if cp < 0x7F {
        return 1;
    }
    if is_zero_width_cp(cp) {
        return 0;
    }
    if is_wide_cp(cp) {
        return 2;
    }
    1
}

/// Zero-allocation iterator over UTF-8 grapheme clusters (combining marks, variation selectors,
/// emoji skin-tone modifiers, ZWJ sequences, regional indicator pairs, and CRLF).
pub struct GraphemeClusters<'a> {
    rest: &'a str,
}

impl<'a> Iterator for GraphemeClusters<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        let mut chars = self.rest.char_indices();
        let (_, first) = chars.next()?;
        let mut end = first.len_utf8();

        // CRLF pair
        if first == '\r' && self.rest[end..].starts_with('\n') {
            end += 1;
            let (head, tail) = self.rest.split_at(end);
            self.rest = tail;
            return Some(head);
        }

        // Regional indicator flag pair (two consecutive RI scalars)
        if is_regional_indicator(first as u32) {
            if let Some((_, next_ch)) = chars.next()
                && is_regional_indicator(next_ch as u32)
            {
                end += next_ch.len_utf8();
            }
            let (head, tail) = self.rest.split_at(end);
            self.rest = tail;
            return Some(head);
        }

        // Attach trailing combining marks, variation selectors, skin-tone modifiers, and ZWJ chains.
        let mut after_zwj = first == '\u{200D}';
        for (idx, ch) in chars {
            if after_zwj {
                end = idx + ch.len_utf8();
                after_zwj = ch == '\u{200D}';
                continue;
            }
            if ch == '\u{200D}' {
                end = idx + ch.len_utf8();
                after_zwj = true;
                continue;
            }
            if is_grapheme_extender(ch) {
                end = idx + ch.len_utf8();
                continue;
            }
            break;
        }

        let (head, tail) = self.rest.split_at(end);
        self.rest = tail;
        Some(head)
    }
}

/// Iterate over extended grapheme clusters in `s` without heap allocation.
#[inline]
pub fn grapheme_clusters(s: &str) -> GraphemeClusters<'_> {
    GraphemeClusters { rest: s }
}

/// Terminal display cell width (0, 1, or 2) of a single grapheme cluster.
pub fn grapheme_display_width(cluster: &str) -> usize {
    let mut chars = cluster.chars();
    let Some(first) = chars.next() else {
        return 0;
    };
    if cluster.len() == first.len_utf8() {
        return char_display_width(first);
    }

    let mut has_fe0f = false;
    let mut has_fe0e = false;
    let mut saw_zwj = first == '\u{200D}';
    let mut has_post_zwj = false;
    let mut ri_count = usize::from(is_regional_indicator(first as u32));
    let mut has_skin = false;
    for ch in chars {
        if saw_zwj && ch != '\u{200D}' {
            has_post_zwj = true;
        }
        match ch {
            '\u{FE0F}' => has_fe0f = true,
            '\u{FE0E}' => has_fe0e = true,
            '\u{200D}' => saw_zwj = true,
            c if is_regional_indicator(c as u32) => ri_count += 1,
            c if is_skin_tone_modifier(c as u32) => has_skin = true,
            _ => {}
        }
    }

    if has_fe0e {
        return char_display_width(first).min(1);
    }
    if ri_count >= 2 || has_fe0f || has_post_zwj || has_skin {
        return 2;
    }
    char_display_width(first)
}

/// Accurate terminal display width of a string (handles ASCII fast path, CJK, emoji,
/// ZWJ sequences, regional indicators, and combining marks).
pub fn str_display_width(s: &str) -> usize {
    if s.is_ascii() {
        return s.bytes().filter(|&b| (0x20..0x7F).contains(&b)).count();
    }
    grapheme_clusters(s).map(grapheme_display_width).sum()
}

// ---------------------------------------------------------------------------
// Minimal ANSI SGR Encoder
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
struct EffectiveStyle {
    fg: Color,
    bg: Color,
    mods: Modifier,
}

impl EffectiveStyle {
    const DEFAULT: Self = Self {
        fg: Color::Reset,
        bg: Color::Reset,
        mods: Modifier::EMPTY,
    };

    #[inline]
    fn from_style(base: Style, span: Style) -> Self {
        let merged = base.patch(span);
        Self {
            fg: merged.fg.unwrap_or(Color::Reset),
            bg: merged.bg.unwrap_or(Color::Reset),
            mods: merged.add_modifier,
        }
    }
}

fn push_sep(buf: &mut String, first: &mut bool) {
    if *first {
        *first = false;
    } else {
        buf.push(';');
    }
}

fn push_fg_code(buf: &mut String, color: Color, first: &mut bool) {
    push_sep(buf, first);
    match color {
        Color::Reset => buf.push_str("39"),
        Color::Black => buf.push_str("30"),
        Color::Red => buf.push_str("31"),
        Color::Green => buf.push_str("32"),
        Color::Yellow => buf.push_str("33"),
        Color::Blue => buf.push_str("34"),
        Color::Magenta => buf.push_str("35"),
        Color::Cyan => buf.push_str("36"),
        Color::Gray => buf.push_str("37"),
        Color::DarkGray => buf.push_str("90"),
        Color::LightRed => buf.push_str("91"),
        Color::LightGreen => buf.push_str("92"),
        Color::LightYellow => buf.push_str("93"),
        Color::LightBlue => buf.push_str("94"),
        Color::LightMagenta => buf.push_str("95"),
        Color::LightCyan => buf.push_str("96"),
        Color::White => buf.push_str("97"),
        Color::Indexed(n) => {
            let _ = write!(buf, "38;5;{n}");
        }
        Color::Rgb(r, g, b) => {
            let _ = write!(buf, "38;2;{r};{g};{b}");
        }
    }
}

fn push_bg_code(buf: &mut String, color: Color, first: &mut bool) {
    push_sep(buf, first);
    match color {
        Color::Reset => buf.push_str("49"),
        Color::Black => buf.push_str("40"),
        Color::Red => buf.push_str("41"),
        Color::Green => buf.push_str("42"),
        Color::Yellow => buf.push_str("43"),
        Color::Blue => buf.push_str("44"),
        Color::Magenta => buf.push_str("45"),
        Color::Cyan => buf.push_str("46"),
        Color::Gray => buf.push_str("47"),
        Color::DarkGray => buf.push_str("100"),
        Color::LightRed => buf.push_str("101"),
        Color::LightGreen => buf.push_str("102"),
        Color::LightYellow => buf.push_str("103"),
        Color::LightBlue => buf.push_str("104"),
        Color::LightMagenta => buf.push_str("105"),
        Color::LightCyan => buf.push_str("106"),
        Color::White => buf.push_str("107"),
        Color::Indexed(n) => {
            let _ = write!(buf, "48;5;{n}");
        }
        Color::Rgb(r, g, b) => {
            let _ = write!(buf, "48;2;{r};{g};{b}");
        }
    }
}

fn push_mod_codes(buf: &mut String, mods: Modifier, first: &mut bool) {
    if mods.contains(Modifier::BOLD) {
        push_sep(buf, first);
        buf.push('1');
    }
    if mods.contains(Modifier::DIM) {
        push_sep(buf, first);
        buf.push('2');
    }
    if mods.contains(Modifier::ITALIC) {
        push_sep(buf, first);
        buf.push('3');
    }
    if mods.contains(Modifier::UNDERLINED) {
        push_sep(buf, first);
        buf.push('4');
    }
    if mods.contains(Modifier::REVERSED) {
        push_sep(buf, first);
        buf.push('7');
    }
    if mods.contains(Modifier::CROSSED_OUT) {
        push_sep(buf, first);
        buf.push('9');
    }
}

fn write_sgr_transition(out: &mut String, cur: EffectiveStyle, next: EffectiveStyle) {
    if cur == next {
        return;
    }
    if next == EffectiveStyle::DEFAULT {
        out.push_str("\x1b[0m");
        return;
    }

    let removed_mods = cur.mods.difference(next.mods);
    out.push_str("\x1b[");
    let mut first = true;

    if !removed_mods.is_empty() {
        // Reset cleanly then apply active attributes so every terminal emulator stays in sync.
        out.push('0');
        first = false;
        push_mod_codes(out, next.mods, &mut first);
        if next.fg != Color::Reset {
            push_fg_code(out, next.fg, &mut first);
        }
        if next.bg != Color::Reset {
            push_bg_code(out, next.bg, &mut first);
        }
    } else {
        let added_mods = next.mods.difference(cur.mods);
        push_mod_codes(out, added_mods, &mut first);
        if next.fg != cur.fg {
            push_fg_code(out, next.fg, &mut first);
        }
        if next.bg != cur.bg {
            push_bg_code(out, next.bg, &mut first);
        }
    }
    out.push('m');
}

fn sanitize_span_single_line(s: &str) -> Cow<'_, str> {
    if !needs_tui_sanitize(s) && !s.contains('\n') {
        return Cow::Borrowed(s);
    }
    let clean = sanitize_for_tui_cow(s);
    if clean.contains('\n') {
        Cow::Owned(clean.replace('\n', " "))
    } else {
        clean
    }
}

/// Encodes a styled `Line` into a sanitized ANSI string with minimal SGR transitions.
/// Always leaves the terminal in default SGR (`\x1b[0m`) if any non-default style was emitted,
/// and never emits background codes unless a span explicitly sets a non-`Color::Reset` bg.
pub fn encode_styled_line(line: &Line<'_>) -> String {
    let mut out = String::new();
    let mut cur = EffectiveStyle::DEFAULT;
    for sp in &line.spans {
        let clean = sanitize_span_single_line(&sp.content);
        if clean.is_empty() {
            continue;
        }
        let next = EffectiveStyle::from_style(line.style, sp.style);
        write_sgr_transition(&mut out, cur, next);
        cur = next;
        out.push_str(&clean);
    }
    if cur != EffectiveStyle::DEFAULT {
        out.push_str("\x1b[0m");
    }
    out
}

/// Truncates a styled `Line` strictly to `<= max_width` terminal display columns on grapheme
/// boundaries (sanitizing span text and preserving styles). Returns `(clamped_line, display_width)`.
pub fn truncate_styled_line(line: &Line<'_>, max_width: usize) -> (Line<'static>, usize) {
    if max_width == 0 || line.spans.is_empty() {
        return (Line::default(), 0);
    }
    let mut out_spans: Vec<Span<'static>> = Vec::with_capacity(line.spans.len());
    let mut cur_w = 0usize;

    'outer: for sp in &line.spans {
        let clean = sanitize_span_single_line(&sp.content);
        if clean.is_empty() {
            continue;
        }
        let style = line.style.patch(sp.style);
        let style = if style.bg.is_none() {
            style.bg(Color::Reset)
        } else {
            style
        };
        let mut piece = String::new();
        for g in grapheme_clusters(&clean) {
            let gw = grapheme_display_width(g);
            if cur_w + gw > max_width {
                if !piece.is_empty() {
                    push_styled_piece(&mut out_spans, &piece, style);
                }
                break 'outer;
            }
            piece.push_str(g);
            cur_w += gw;
        }
        if !piece.is_empty() {
            push_styled_piece(&mut out_spans, &piece, style);
        }
    }

    (Line::from(out_spans), cur_w)
}

/// Encodes a styled `Line` clamped strictly to `<= max_width` display columns.
/// Returns `(encoded_ansi, actual_display_width)`.
pub fn encode_styled_line_clamped(line: &Line<'_>, max_width: usize) -> (String, usize) {
    let (clamped, w) = truncate_styled_line(line, max_width);
    (encode_styled_line(&clamped), w)
}

// ---------------------------------------------------------------------------
// UTF-8-Safe Width-Aware Styled Line Wrapping
// ---------------------------------------------------------------------------

pub(crate) fn push_styled_piece(spans: &mut Vec<Span<'static>>, text: &str, style: Style) {
    if text.is_empty() {
        return;
    }
    let normalized = if style.bg.is_none() {
        style.bg(Color::Reset)
    } else {
        style
    };
    if let Some(last) = spans.last_mut()
        && last.style == normalized
    {
        last.content.to_mut().push_str(text);
        return;
    }
    spans.push(Span::styled(text.to_string(), normalized));
}

fn sanitize_line_spans(line: &Line<'_>) -> Line<'static> {
    let mut spans = Vec::with_capacity(line.spans.len());
    for sp in &line.spans {
        let clean = sanitize_span_single_line(&sp.content);
        if !clean.is_empty() {
            let st = line.style.patch(sp.style);
            push_styled_piece(&mut spans, &clean, st);
        }
    }
    Line::from(spans)
}

#[inline]
fn is_wrap_whitespace(sym: &str) -> bool {
    sym == "\u{200b}" || (sym != "\u{00a0}" && sym.chars().all(char::is_whitespace))
}

/// Single-source-of-truth UTF-8-safe width-aware wrapper for styled `Line`s.
///
/// Guarantees:
/// - Every returned visual `Line` has display width `<= max_width.max(1)`.
/// - Every returned span is sanitized (zero ANSI escapes, tabs, CR, or control chars)
///   and has explicit `bg` (defaulting to `Color::Reset`).
/// - Word-wraps on whitespace boundaries when words fit, and hard-breaks oversized
///   tokens (URLs/paths/long identifiers/CJK) cleanly on Unicode grapheme boundaries.
/// - Zero panics on CJK, emoji, ZWJ sequences, combining marks, or narrow widths.
/// - Every logical input `Line` emits at least 1 visual `Line`.
pub fn wrap_styled_lines(lines: &[Line<'_>], max_width: usize) -> Vec<Line<'static>> {
    let width = max_width.max(1);
    let mut out: Vec<Line<'static>> = Vec::with_capacity(lines.len());

    for raw_line in lines {
        let clean = sanitize_line_spans(raw_line);
        if clean.spans.is_empty() {
            out.push(Line::default());
            continue;
        }
        if clean.width() <= width {
            out.push(clean);
            continue;
        }

        struct Run<'a> {
            is_ws: bool,
            items: Vec<(&'a str, Style, usize)>,
            width: usize,
        }

        let mut runs: Vec<Run<'_>> = Vec::new();
        for sp in &clean.spans {
            for sym in grapheme_clusters(&sp.content) {
                let gw = grapheme_display_width(sym);
                let ws = is_wrap_whitespace(sym);
                if gw == 0 && !ws {
                    continue;
                }
                if gw > width {
                    continue;
                }
                if let Some(last) = runs.last_mut()
                    && last.is_ws == ws
                {
                    last.items.push((sym, sp.style, gw));
                    last.width += gw;
                } else {
                    runs.push(Run {
                        is_ws: ws,
                        items: vec![(sym, sp.style, gw)],
                        width: gw,
                    });
                }
            }
        }

        if runs.is_empty() {
            out.push(Line::default());
            continue;
        }

        let start_out_len = out.len();
        let mut cur_spans: Vec<Span<'static>> = Vec::new();
        let mut cur_w = 0usize;
        let mut cur_has_word = false;
        let mut pending_ws: Option<Vec<(&str, Style, usize)>> = None;
        let mut pending_ws_w = 0usize;

        for (run_idx, run) in runs.into_iter().enumerate() {
            if run.is_ws {
                if cur_w == 0 {
                    if run_idx == 0 {
                        for (sym, st, gw) in run.items {
                            if gw == 0 {
                                continue;
                            }
                            if cur_w + gw > width && cur_w > 0 {
                                out.push(Line::from(std::mem::take(&mut cur_spans)));
                                cur_w = 0;
                            }
                            push_styled_piece(&mut cur_spans, sym, st);
                            cur_w += gw;
                        }
                    }
                } else {
                    pending_ws = Some(run.items);
                    pending_ws_w = run.width;
                }
                continue;
            }

            if cur_w + pending_ws_w + run.width <= width {
                if let Some(ws_items) = pending_ws.take() {
                    for (sym, st, gw) in ws_items {
                        if gw > 0 {
                            push_styled_piece(&mut cur_spans, sym, st);
                        }
                    }
                    cur_w += pending_ws_w;
                    pending_ws_w = 0;
                }
                for (sym, st, gw) in run.items {
                    push_styled_piece(&mut cur_spans, sym, st);
                    cur_w += gw;
                }
                cur_has_word = true;
            } else if run.width <= width {
                pending_ws = None;
                pending_ws_w = 0;
                if !cur_spans.is_empty() || cur_w > 0 {
                    out.push(Line::from(std::mem::take(&mut cur_spans)));
                    cur_w = 0;
                }
                for (sym, st, gw) in run.items {
                    push_styled_piece(&mut cur_spans, sym, st);
                    cur_w += gw;
                }
                cur_has_word = true;
            } else {
                pending_ws = None;
                pending_ws_w = 0;
                let first_gw = run.items.first().map(|(_, _, gw)| *gw).unwrap_or(0);
                if cur_has_word || (cur_w > 0 && cur_w + first_gw > width) {
                    out.push(Line::from(std::mem::take(&mut cur_spans)));
                    cur_w = 0;
                    cur_has_word = false;
                }
                for (sym, st, gw) in run.items {
                    if cur_w + gw > width && cur_w > 0 {
                        out.push(Line::from(std::mem::take(&mut cur_spans)));
                        cur_w = 0;
                    }
                    push_styled_piece(&mut cur_spans, sym, st);
                    cur_w += gw;
                    cur_has_word = true;
                }
            }
        }

        if !cur_spans.is_empty() || out.len() == start_out_len {
            out.push(Line::from(cur_spans));
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unicode_tables_are_strictly_sorted_and_disjoint() {
        for table in [ZERO_WIDTH_RANGES, WIDE_RANGES] {
            for win in table.windows(2) {
                assert!(win[0].0 <= win[0].1, "inverted range {:?}", win[0]);
                assert!(win[0].1 < win[1].0, "overlapping/unsorted {:?} vs {:?}", win[0], win[1]);
            }
        }
        // Verify ZERO_WIDTH_RANGES and WIDE_RANGES never overlap
        for &(lo, hi) in ZERO_WIDTH_RANGES {
            assert!(!in_ranges(lo, WIDE_RANGES), "overlap at U+{lo:04X}");
            assert!(!in_ranges(hi, WIDE_RANGES), "overlap at U+{hi:04X}");
        }
    }

    #[test]
    fn char_and_str_display_width_handles_ascii_cjk_combining_and_emoji() {
        assert_eq!(char_display_width('a'), 1);
        assert_eq!(char_display_width(' '), 1);
        assert_eq!(char_display_width('\x1b'), 0);
        assert_eq!(char_display_width('─'), 1);
        assert_eq!(char_display_width('│'), 1);
        assert_eq!(char_display_width('⠋'), 1);
        assert_eq!(char_display_width('你'), 2);
        assert_eq!(char_display_width('Ａ'), 2);
        assert_eq!(char_display_width('🚀'), 2);
        assert_eq!(char_display_width('\u{0301}'), 0);
        assert_eq!(char_display_width('\u{200B}'), 0);
        assert_eq!(char_display_width('\u{FE0F}'), 0);

        assert_eq!(str_display_width("hello"), 5);
        assert_eq!(str_display_width("你好世界hi"), 10);
        // Combining acute accent attaches to 'e' -> width 1
        assert_eq!(str_display_width("cafe\u{0301}"), 4);
        // ZWJ emoji sequence -> single cluster width 2
        assert_eq!(str_display_width("👨\u{200D}👩\u{200D}👧\u{200D}👦"), 2);
        // Regional indicator flag pair -> width 2
        assert_eq!(str_display_width("🇺🇸"), 2);
        // Emoji with FE0F selector -> width 2
        assert_eq!(str_display_width("❤\u{FE0F}"), 2);
        // Skin tone modifier -> width 2
        assert_eq!(str_display_width("👍🏽"), 2);
    }

    #[test]
    fn sgr_encoder_uses_minimal_resets_and_preserves_transparent_bg() {
        let plain = Line::from(Span::styled("hello", Style::default().fg(Color::Reset).bg(Color::Reset)));
        assert_eq!(encode_styled_line(&plain), "hello");

        let colored = Line::from(vec![
            Span::styled("red", Style::default().fg(Color::Red).bg(Color::Reset)),
            Span::styled("green", Style::default().fg(Color::Green).bg(Color::Reset)),
            Span::styled("rgb", Style::default().fg(Color::Rgb(10, 20, 30))),
        ]);
        let enc = encode_styled_line(&colored);
        // No unnecessary intermediate 0m reset and no 49/bg codes emitted
        assert_eq!(enc, "\x1b[31mred\x1b[32mgreen\x1b[38;2;10;20;30mrgb\x1b[0m");

        // Bold -> non-bold cleanly resets and sets new fg
        let bold_to_plain = Line::from(vec![
            Span::styled("B", Style::default().fg(Color::Cyan).bold()),
            Span::styled("p", Style::default().fg(Color::Yellow)),
        ]);
        assert_eq!(encode_styled_line(&bold_to_plain), "\x1b[1;36mB\x1b[0;33mp\x1b[0m");

        // Explicit bg (e.g. modal button) emits bg code, then resets at end
        let btn = Line::from(Span::styled(
            " OK ",
            Style::default().fg(Color::Black).bg(Color::Green).bold(),
        ));
        assert_eq!(encode_styled_line(&btn), "\x1b[1;30;42m OK \x1b[0m");

        // Raw CSI/OSC/CR injection inside span text is sanitized before encoding
        let hostile = Line::from(Span::styled(
            "\x1b[2J\x1b]0;evil\x07old\rNEW",
            Style::default().fg(Color::Red),
        ));
        assert_eq!(encode_styled_line(&hostile), "\x1b[31mNEW\x1b[0m");
    }

    #[test]
    fn wrap_and_truncate_preserve_styles_across_utf8_cjk_emoji_and_combining() {
        let style_a = Style::default().fg(Color::Cyan).bold();
        let style_b = Style::default().fg(Color::Yellow);
        let line = Line::from(vec![
            Span::styled("你好世界", style_a),
            Span::styled(" cafe\u{0301} 🚀🔥 end", style_b),
        ]);

        for max_w in [1, 2, 3, 5, 8, 12] {
            let wrapped = wrap_styled_lines(std::slice::from_ref(&line), max_w);
            assert!(!wrapped.is_empty());
            for row in &wrapped {
                assert!(
                    row.width() <= max_w,
                    "row {:?} exceeded max_w={max_w} (got {})",
                    row.plain_text(),
                    row.width()
                );
                for sp in &row.spans {
                    assert_eq!(sp.style.bg, Some(Color::Reset));
                }
            }
            let (trunc, tw) = truncate_styled_line(&line, max_w);
            assert!(tw <= max_w);
            assert_eq!(trunc.width(), tw);
        }

        // Verify styles are preserved when wrapping across a multi-span word boundary
        let wrapped8 = wrap_styled_lines(&[line], 8);
        assert_eq!(wrapped8[0].plain_text(), "你好世界");
        assert_eq!(wrapped8[0].spans[0].style.fg, Some(Color::Cyan));
        assert!(wrapped8[0].spans[0].style.add_modifier.contains(Modifier::BOLD));
        assert!(wrapped8.iter().skip(1).any(|l| l.spans.iter().any(|s| s.style.fg == Some(Color::Yellow))));
    }
}
