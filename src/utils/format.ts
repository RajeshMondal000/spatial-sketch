export function format(value: number | null, digits = 2) {
  return value === null ? "--" : value.toFixed(digits);
}
