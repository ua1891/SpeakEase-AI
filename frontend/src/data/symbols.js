// 16 labelled everyday communication symbols.
// Clicking a symbol inserts its text keyword into the editor so the exact same
// text prediction pipeline handles both typing and symbol taps (no image AI).
export const SYMBOLS = [
  { id: "water", label: "Water", keyword: "water", icon: "💧", category: "Need" },
  { id: "food", label: "Food", keyword: "food", icon: "🍎", category: "Need" },
  { id: "help", label: "Help", keyword: "help", icon: "🆘", category: "Urgent" },
  { id: "rest", label: "Rest", keyword: "rest", icon: "🛏️", category: "Need" },
  { id: "cold", label: "Cold", keyword: "cold", icon: "❄️", category: "Feeling" },
  { id: "hot", label: "Hot", keyword: "hot", icon: "🔥", category: "Feeling" },
  { id: "pain", label: "Pain", keyword: "pain", icon: "🩹", category: "Urgent" },
  { id: "doctor", label: "Doctor", keyword: "doctor", icon: "🩺", category: "Urgent" },
  { id: "bathroom", label: "Bathroom", keyword: "bathroom", icon: "🚻", category: "Need" },
  { id: "more", label: "More", keyword: "more", icon: "➕", category: "Response" },
  { id: "no", label: "No", keyword: "no", icon: "✋", category: "Response" },
  { id: "please", label: "Please", keyword: "please", icon: "🙏", category: "Response" },
  { id: "home", label: "Home", keyword: "home", icon: "🏠", category: "Place" },
  { id: "phone", label: "Phone", keyword: "phone", icon: "📱", category: "Object" },
  { id: "music", label: "Music", keyword: "music", icon: "🎵", category: "Activity" },
  { id: "tired", label: "Tired", keyword: "tired", icon: "😴", category: "Feeling" },
];

// Always-available fixed quick phrases (work even when the backend is offline).
export const QUICK_PHRASES = [
  "Yes, please.",
  "No, thank you.",
  "Please help me.",
  "Thank you very much.",
  "I need a glass of water.",
  "Please give me a moment.",
];
