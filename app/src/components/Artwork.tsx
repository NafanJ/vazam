import React, { useEffect, useState } from 'react';
import { Image, Text, View } from 'react-native';
import { cacheArtwork } from '../storage/artwork';
import { colors } from '../ui';
export function Artwork({ uri, label, size = 64 }: { uri?: string | null; label: string; size?: number }) {
  const [cached, setCached] = useState<{ original: string; local: string } | null>(null);
  useEffect(() => {
    let active = true;
    if (uri) { void cacheArtwork(uri).then(local => { if (active) { setCached({ original: uri, local }); } }); }
    return () => { active = false; };
  }, [uri]);
  const [failed, setFailed] = useState<string | null>(null);
  const style = { width: size, height: size, borderRadius: 12, backgroundColor: colors.line };
  return uri && failed !== uri ? <Image accessibilityLabel={label} source={{ uri: cached?.original === uri ? cached.local : uri }} style={style} onError={() => setFailed(uri)} /> : <View accessibilityLabel={label} style={[style, { alignItems: 'center', justifyContent: 'center' }]}><Text style={{ color: colors.muted, fontSize: 24 }}>{label.slice(0, 1)}</Text></View>;
}
