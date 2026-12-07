export interface StereoCheckerboardOptions {
  columns: number;
  rows: number;
  squareSizeMm: number;
}

/** Build a printable SVG checkerboard using inner-corner dimensions. */
export function createStereoCheckerboardSvg({
  columns,
  rows,
  squareSizeMm,
}: StereoCheckerboardOptions): string {
  const safeColumns = Math.max(3, Math.floor(columns));
  const safeRows = Math.max(3, Math.floor(rows));
  const margin = squareSizeMm / 2;
  const width = (safeColumns + 2) * squareSizeMm;
  const height = (safeRows + 2) * squareSizeMm;

  let squares = "";
  // A 9 x 6 inner-corner board needs 10 x 7 squares.
  for (let row = 0; row <= safeRows; row++) {
    for (let col = 0; col <= safeColumns; col++) {
      if ((row + col) % 2 === 0) {
        const x = margin + col * squareSizeMm;
        const y = margin + row * squareSizeMm;
        squares += `<rect x="${x}" y="${y}" width="${squareSizeMm}" height="${squareSizeMm}" fill="#000"/>`;
      }
    }
  }

  return `
    <svg xmlns="http://www.w3.org/2000/svg"
         width="${width}mm"
         height="${height}mm"
         viewBox="0 0 ${width} ${height}">
      <rect width="${width}" height="${height}" fill="white"/>
      ${squares}
    </svg>
  `;
}
