/** The running build's stamp (next.config.mjs), for open pages to notice a rebuild. */
export async function GET() {
  return Response.json({ build: process.env.AEE_BUILD ?? "" }, { headers: { "Cache-Control": "no-store" } });
}
