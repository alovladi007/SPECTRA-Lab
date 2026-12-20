# LZMA-JS decoder

The optional compact offline preview uses the decode-only script from [LZMA-JS 2.3.2](https://www.npmjs.com/package/lzma/v/2.3.2). The production dashboard does not load it. No compressed data is accepted from visitors. This script only unpacks JSON embedded at build time.

Source archive `https://registry.npmjs.org/lzma/-/lzma-2.3.2.tgz`, SHA-256 `8bdab21a2d4f108f85c500fde1a632d0d859eba71f14cc921d60d7c5c99b8f68`. The original `package/src/lzma-d.js` has SHA-256 `5995a52fee48eb099976d754de8dda1d5d2b8f0400c2393faefacc4bbf7e6f7b`. The vendored copy strips trailing whitespace and uses an Int8Array for the dictionary window to bound memory. The build verifies the normalized file and includes the MIT license in the offline notices.
