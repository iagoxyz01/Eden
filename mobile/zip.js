"use strict";
/** An uncompressed ZIP of {path, bytes}: Python wants its own library in one, and a person their sprites. */
function zip(list) {
  const encoder = new TextEncoder();
  const table = Uint32Array.from({ length: 256 }, (_, n) => {
    for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1;
    return n;
  });
  const parts = [], index = [];
  let at = 0;
  for (const { path, bytes } of list) {
    let crc = -1;
    for (const byte of bytes) crc = table[(crc ^ byte) & 255] ^ (crc >>> 8);
    const name = encoder.encode(path), about = new DataView(new ArrayBuffer(26));
    about.setUint16(0, 20, true); // version, then flags, method, time and date
    about.setUint16(8, 33, true);
    about.setUint32(10, ~crc >>> 0, true);
    about.setUint32(14, bytes.length, true);
    about.setUint32(18, bytes.length, true);
    about.setUint16(22, name.length, true);
    const place = new DataView(new ArrayBuffer(14));
    place.setUint32(10, at, true);
    parts.push(Uint8Array.of(80, 75, 3, 4), about, name, bytes);
    index.push(Uint8Array.of(80, 75, 1, 2, 20, 0), about, place, name);
    at += 30 + name.length + bytes.length;
  }
  const end = new DataView(new ArrayBuffer(18));
  end.setUint16(4, list.length, true);
  end.setUint16(6, list.length, true);
  end.setUint32(8, index.reduce((sum, part) => sum + part.byteLength, 0), true);
  end.setUint32(12, at, true);
  return new Blob([...parts, ...index, Uint8Array.of(80, 75, 5, 6), end]);
}
