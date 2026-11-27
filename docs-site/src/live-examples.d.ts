declare module "virtual:live-examples" {
  export interface LiveExampleEntry {
    load: () => Promise<{
      default: (console: Pick<Console, "log">) => Promise<void>;
    }>;
    gpu: boolean;
  }
  const registry: Record<string, LiveExampleEntry>;
  export default registry;
}
