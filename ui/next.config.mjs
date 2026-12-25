/** The gateway serves this as plain files, so it exports to static HTML. */
const config = {
  output: "export",
  // FastAPI already serves app/webui at /assets; the build lands in its dist/.
  // `next dev` serves its own files from the root.
  assetPrefix: process.env.NODE_ENV === "production" ? "/assets/dist" : undefined,
  images: { unoptimized: true },
  devIndicators: false,
  // For `next dev`: forward API calls to a running gateway.
  ...(process.env.NODE_ENV === "production"
    ? {}
    : {
        rewrites: async () => {
          const gateway = process.env.GATEWAY_URL ?? "http://127.0.0.1:8765";
          return ["/v1/:path*", "/health", "/assets/:path*"].map((source) => ({
            source,
            destination: `${gateway}${source}`,
          }));
        },
      }),
};
export default config;
