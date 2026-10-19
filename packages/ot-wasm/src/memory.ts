/** A WebAssembly memory refusal; the next call needs no load(). */
export interface CapacityError extends RangeError {
  readonly code: 'TOO_LARGE';
  readonly details: CapacityDetails;
}

/** Numbers describe a failed buffer request and committed wasm memory. */
export interface CapacityDetails {
  readonly function: string;
  /** 'allocator' when the exact internal structure is unknown. */
  readonly phase: string;
  readonly requestedBytes: number;
  /** Unknown: committed pages include free allocator space. */
  readonly inUseBytes: null;
  readonly memoryBytes: number;
  readonly committedBytes: number;
  readonly limitBytes: number;
  readonly allocationLimitBytes: number;
  readonly input: Readonly<Record<string, number | readonly number[]>>;
  readonly parameters: Readonly<Record<string, unknown>>;
  /** True for a checked Rust Layout refusal before the allocator. */
  readonly capacityOverflow?: boolean;
  readonly alignment?: number;
  readonly functionId?: number;
  readonly phaseId?: number;
  readonly recoveryMilliseconds?: number;
  readonly elements?: number;
  readonly elementBytes?: number;
  /** Rounded down fresh-instance estimate, in estimateUnit; never an admission guarantee. */
  readonly estimatedMaxInput?: number;
  readonly estimatedInputShape?: readonly number[];
  readonly estimateUnit?: string;
  /** Growth law, failed-structure scaling, working-set model and limits, or omission reason. */
  readonly estimateMethod?: string;
  /** Measured report-42 success at the stated parameters, not a universal capacity. */
  readonly capacityReference?: {
    readonly report: number;
    readonly size: number;
    readonly limitBytes: number;
    readonly unit: string;
    readonly parameters: string;
  };
  readonly capacityEstimate?: {
    /** A single-buffer ceiling, not a whole-input estimate. */
    readonly maximumElements?: number;
    /** Fresh-instance pairwise estimate at the original dimension. */
    readonly maximumEqualSamples?: number;
    readonly failingSamples?: number;
    readonly method: string;
  };
}
