/**
 * TB-OS V2.0 — Antibiotic Resistance Prediction Dashboard
 * Two-Colour Antibiotic Ranking & Probability Utilities
 *
 * FRONTEND VISUALIZATION & RELATIVE RANKING ONLY.
 * Does NOT alter the underlying research model threshold (0.50 / 50%),
 * backend prediction logic, model weights, or independent probabilities.
 *
 * Two-Colour Ranking Rules:
 * 1. Final Fusion resistance probabilities are sorted from highest to lowest.
 * 2. Deterministic Tie-Breaker: If probabilities are identical at the 3rd-place boundary,
 *    ties are broken deterministically by alphabetical order of the antibiotic key
 *    ('EMB' < 'INH' < 'PZA' < 'RIF' < 'STR').
 * 3. Assign GREEN to the top three (3) antibiotics with the highest probabilities ('TOP 3').
 * 4. Assign RED to the bottom two (2) antibiotics with the lowest probabilities ('BOTTOM 2').
 * 5. Relative ranking indicators are strictly visual rankings of model outputs, NOT clinical diagnoses.
 */

export const PROVISIONAL_RESEARCH_THRESHOLD = 0.50;

/**
 * Normalizes input (decimal 0.0..1.0, percentage 0..100, string percentage, or prediction object)
 * into a canonical probability number between 0.0 and 1.0.
 *
 * @param {number|string|object} value
 * @returns {number} probability in [0.0, 1.0]
 */
export function normalizeProbability(value) {
  if (value === null || value === undefined) return 0;

  if (typeof value === 'object') {
    if (typeof value.probability === 'number') {
      return normalizeProbability(value.probability);
    }
    if (typeof value.percentage === 'number') {
      return normalizeProbability(value.percentage);
    }
    return 0;
  }

  if (typeof value === 'string') {
    const clean = value.replace('%', '').trim();
    const num = parseFloat(clean);
    if (isNaN(num)) return 0;
    if (value.includes('%')) {
      return num / 100;
    }
    return num > 1.0 ? num / 100 : num;
  }

  if (typeof value === 'number') {
    if (isNaN(value)) return 0;
    return value > 1.0 ? value / 100 : value;
  }

  return 0;
}

/**
 * Ranks antibiotics based on their final Fusion resistance probabilities.
 *
 * Rules:
 * - Sort the 5 antibiotics descending by final Fusion probability.
 * - Deterministic tie-breaker: alphabetical by antibiotic key.
 * - Assign GREEN to Top 3 (label: 'TOP 3').
 * - Assign RED to Bottom 2 (label: 'BOTTOM 2').
 *
 * @param {Object} predictions - Map of antibiotic keys to prediction objects
 * @returns {Object} Map of antibiotic keys to ranking metadata and styles
 */
export function rankAntibiotics(predictions) {
  if (!predictions || typeof predictions !== 'object') {
    return {};
  }

  const keys = ['RIF', 'INH', 'EMB', 'STR', 'PZA'].filter((k) => predictions[k]);

  // Extract probability for each antibiotic
  const entries = keys.map((key) => {
    const item = predictions[key];
    let prob = 0;
    if (item?.model_breakdown?.fusion_probability !== undefined) {
      prob = Number(item.model_breakdown.fusion_probability);
    } else if (typeof item?.percentage === 'number') {
      prob = item.percentage / 100;
    } else if (typeof item?.probability === 'number') {
      prob = Number(item.probability);
    }
    return { key, prob, item };
  });

  // Sort descending by probability.
  // Deterministic tie-breaker: alphabetical order of key when probabilities are equal.
  entries.sort((a, b) => {
    if (b.prob !== a.prob) {
      return b.prob - a.prob; // Higher probability first
    }
    return a.key.localeCompare(b.key);
  });

  const rankMap = {};
  entries.forEach((entry, index) => {
    const isTop3 = index < 3;
    rankMap[entry.key] = {
      rank: index + 1,
      isTop3,
      category: isTop3 ? 'top3' : 'bottom2',
      label: isTop3 ? 'TOP 3' : 'BOTTOM 2',
      color: isTop3 ? 'green' : 'red',
      colorName: isTop3 ? 'GREEN' : 'RED',
      description: isTop3
        ? 'Relative rank: Top 3 highest predicted resistance'
        : 'Relative rank: Bottom 2 lowest predicted resistance',
      // UI Tailwind styling matching TB-OS dark aesthetic
      cardBgBorder: isTop3
        ? 'bg-gradient-to-b from-emerald-950/20 via-black/40 to-black/60 border-emerald-500/30 shadow-[0_0_30px_rgba(16,185,129,0.08)]'
        : 'bg-gradient-to-b from-rose-950/20 via-black/40 to-black/60 border-rose-500/30 shadow-[0_0_30px_rgba(244,63,94,0.08)]',
      badge: isTop3
        ? 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30'
        : 'bg-rose-500/10 text-rose-400 border-rose-500/30',
      badgeText: isTop3 ? 'text-emerald-400' : 'text-rose-400',
      textColor: isTop3 ? 'text-emerald-400' : 'text-rose-400',
      barColor: isTop3 ? 'bg-emerald-500' : 'bg-rose-500',
      borderColor: isTop3 ? 'border-emerald-500/30' : 'border-rose-500/30',
      glow: isTop3 ? 'shadow-[0_0_30px_rgba(16,185,129,0.08)]' : 'shadow-[0_0_30px_rgba(244,63,94,0.08)]',
      iconColor: isTop3 ? 'text-emerald-400' : 'text-rose-400',
    };
  });

  return rankMap;
}

/**
 * Backward-compatible helper for mapping a single probability to styling if needed.
 * Note: Under the TB-OS two-colour ranking system, rankAntibiotics() is preferred
 * to dynamically determine GREEN (top 3) vs RED (bottom 2).
 */
export function getProbabilityBand(value) {
  const p = normalizeProbability(value);
  const isHigh = p >= 0.50;
  return {
    band: isHigh ? 'high' : 'low',
    status: isHigh ? 'higher' : 'lower',
    label: isHigh ? 'TOP 3' : 'BOTTOM 2',
    color: isHigh ? 'green' : 'red',
    colorName: isHigh ? 'GREEN' : 'RED',
    description: isHigh ? 'Relative rank: Upper range' : 'Relative rank: Lower range',
    cardBgBorder: isHigh
      ? 'bg-gradient-to-b from-emerald-950/20 via-black/40 to-black/60 border-emerald-500/30 shadow-[0_0_30px_rgba(16,185,129,0.08)]'
      : 'bg-gradient-to-b from-rose-950/20 via-black/40 to-black/60 border-rose-500/30 shadow-[0_0_30px_rgba(244,63,94,0.08)]',
    badge: isHigh
      ? 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30'
      : 'bg-rose-500/10 text-rose-400 border-rose-500/30',
    badgeText: isHigh ? 'text-emerald-400' : 'text-rose-400',
    textColor: isHigh ? 'text-emerald-400' : 'text-rose-400',
    barColor: isHigh ? 'bg-emerald-500' : 'bg-rose-500',
    borderColor: isHigh ? 'border-emerald-500/30' : 'border-rose-500/30',
    glow: isHigh ? 'shadow-[0_0_30px_rgba(16,185,129,0.08)]' : 'shadow-[0_0_30px_rgba(244,63,94,0.08)]',
    iconColor: isHigh ? 'text-emerald-400' : 'text-rose-400',
  };
}
