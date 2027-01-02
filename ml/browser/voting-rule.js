// The rule the page used with the 24-letter classifier, before the sequence model.
// voted_events in ml/evaluate_sequence.py is a port, and ml/tests compares the two.
const VOTE_WINDOW_MS = 800;
const HOLD_MS = 600;
const MIN_SHARE = 0.6;
const MIN_FRAMES = 3;

let recentVotes = [];
let lastSeenAt = 0;
let currentLetter = "";

// Pick the letter to show from the last VOTE_WINDOW_MS of results instead
// of reacting to every frame. One blurry or uncertain frame no longer blanks or
// flips the letter. The window is measured in time, so it works at any frame
// rate; the standalone webcam uses the same rule (StablePrediction in
// ml/asl_model.py).
function updateVotes(letter, confidence, now) {
  recentVotes.push({ time: now, letter, confidence });

  while (recentVotes[0].time <= now - VOTE_WINDOW_MS) {
    recentVotes.shift();
  }

  const weights = new Map();
  const counts = new Map();

  for (const vote of recentVotes) {
    if (vote.letter) {
      weights.set(vote.letter, (weights.get(vote.letter) || 0) + vote.confidence);
      counts.set(vote.letter, (counts.get(vote.letter) || 0) + 1);
    }
  }

  let leader = "";
  let total = 0;

  for (const [candidate, weight] of weights) {
    total += weight;

    if (!leader || weight > weights.get(leader)) {
      leader = candidate;
    }
  }

  // A letter locks in once the window is half full and the letter leads the
  // confidence-weighted vote and appears in at least half of the frames.
  const locked =
    leader !== "" &&
    now - recentVotes[0].time >= VOTE_WINDOW_MS / 2 &&
    weights.get(leader) / Math.max(total, 1e-9) >= MIN_SHARE &&
    counts.get(leader) >= Math.max(MIN_FRAMES, recentVotes.length / 2);

  if (locked && leader !== currentLetter) {
    currentLetter = leader;
    lastSeenAt = now;
  } else if (currentLetter && letter === currentLetter) {
    // The grace period counts from the last frame that showed the letter.
    lastSeenAt = now;
  }

  if (currentLetter && now - lastSeenAt > HOLD_MS) {
    currentLetter = "";
  }
}

