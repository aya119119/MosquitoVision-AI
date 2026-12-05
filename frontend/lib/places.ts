/** Towns used to give a 50 km square a human name ("Tangier area"). Coordinates are approximate town centres. */
const TOWNS: [string, number, number][] = [
  // Morocco (and the two Spanish cities on its coast)
  ["Tangier", 35.77, -5.80], ["Tétouan", 35.57, -5.37], ["Ceuta", 35.89, -5.32], ["Chefchaouen", 35.17, -5.27],
  ["Larache", 35.19, -6.16], ["Al Hoceima", 35.25, -3.93], ["Nador", 35.17, -2.93], ["Melilla", 35.29, -2.94],
  ["Oujda", 34.68, -1.91], ["Taza", 34.21, -4.01], ["Fès", 34.03, -5.00], ["Meknès", 33.89, -5.55],
  ["Ifrane", 33.53, -5.11], ["Kénitra", 34.26, -6.58], ["Rabat", 34.02, -6.84], ["Mohammedia", 33.69, -7.38],
  ["Casablanca", 33.57, -7.59], ["Settat", 33.00, -7.62], ["El Jadida", 33.25, -8.50], ["Khouribga", 32.88, -6.91],
  ["Béni Mellal", 32.34, -6.36], ["Safi", 32.30, -9.24], ["Marrakech", 31.63, -8.01], ["Essaouira", 31.51, -9.77],
  ["Errachidia", 31.93, -4.43], ["Ouarzazate", 30.92, -6.89], ["Agadir", 30.43, -9.60], ["Taroudant", 30.47, -8.88],
  ["Guelmim", 28.99, -10.06], ["Laâyoune", 27.15, -13.20], ["Dakhla", 23.68, -15.96],
  // Main cities of the other study countries
  ["Algiers", 36.75, 3.06], ["Oran", 35.70, -0.63], ["Constantine", 36.37, 6.61], ["Annaba", 36.90, 7.77],
  ["Tunis", 36.81, 10.18], ["Sfax", 34.74, 10.76], ["Sousse", 35.83, 10.64], ["Madrid", 40.42, -3.70],
  ["Barcelona", 41.39, 2.17], ["Valencia", 39.47, -0.38], ["Seville", 37.39, -5.98], ["Málaga", 36.72, -4.42],
  ["Cádiz", 36.53, -6.29], ["Murcia", 37.99, -1.13], ["Alicante", 38.35, -0.48], ["Bilbao", 43.26, -2.93],
  ["Zaragoza", 41.65, -0.89], ["Palma", 39.57, 2.65], ["Lisbon", 38.72, -9.14], ["Porto", 41.15, -8.61],
  ["Faro", 37.02, -7.93], ["Paris", 48.86, 2.35], ["Marseille", 43.30, 5.37], ["Lyon", 45.76, 4.84],
  ["Toulouse", 43.60, 1.44], ["Nice", 43.70, 7.27], ["Montpellier", 43.61, 3.88], ["Bordeaux", 44.84, -0.58],
  ["Nantes", 47.22, -1.55], ["Strasbourg", 48.57, 7.75], ["Rome", 41.90, 12.50], ["Milan", 45.46, 9.19],
  ["Naples", 40.85, 14.27], ["Turin", 45.07, 7.69], ["Bologna", 44.49, 11.34], ["Florence", 43.77, 11.26],
  ["Venice", 45.44, 12.32], ["Palermo", 38.12, 13.36], ["Bari", 41.12, 16.87], ["Cagliari", 39.22, 9.12],
];

/** "Tangier area" when a town lies in or next to the square, otherwise the coordinates. */
export function placeName(lat: number, lon: number): string {
  let best: [string, number] | null = null;
  for (const [name, y, x] of TOWNS) {
    const d = Math.hypot(y - lat, (x - lon) * Math.cos((lat * Math.PI) / 180));
    if (d < 0.45 && (!best || d < best[1])) best = [name, d];
  }
  return best ? `${best[0]} area` : `${lat.toFixed(2)}°, ${lon.toFixed(2)}°`;
}
