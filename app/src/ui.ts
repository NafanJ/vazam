import { StyleSheet } from 'react-native';

// Android recognition-first palette.
export const colors = { bg: '#101417', panel: '#24292e', text: '#f5f6f7', muted: '#a6aeb5', accent: '#007ac2', accent2: '#007ac2', danger: '#ff8192', line: '#343d44', good: '#54d992' };
export const ui = StyleSheet.create({
  page: { flex: 1, backgroundColor: colors.bg },
  content: { padding: 18, gap: 16, flexGrow: 1, width: '100%', maxWidth: 480, alignSelf: 'center' },
  title: { color: colors.text, fontSize: 27, fontWeight: '700' },
  text: { color: colors.text, fontSize: 15, lineHeight: 22 },
  muted: { color: colors.muted, fontSize: 13, lineHeight: 20 },
  label: { color: colors.muted, fontSize: 12, fontWeight: '600', letterSpacing: .5 },
  panel: { backgroundColor: colors.panel, borderWidth: 1, borderColor: colors.line, padding: 16, borderRadius: 16, gap: 8 },
  button: { backgroundColor: colors.accent, minHeight: 52, borderRadius: 16, padding: 16, alignItems: 'center', justifyContent: 'center' },
  buttonText: { color: '#fff', fontWeight: '700', fontSize: 16 },
  link: { color: '#74c6ff', fontSize: 14, paddingVertical: 10 },
  error: { color: colors.danger, fontSize: 14, lineHeight: 21 },
  input: { borderWidth: 1, borderColor: colors.line, borderRadius: 12, padding: 15, color: colors.text, fontSize: 16, backgroundColor: colors.panel },
});
