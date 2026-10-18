/** A caught memory-capacity refusal. The instance remains usable on covered paths. */
export interface CapacityError extends RangeError {
  readonly code: 'TOO_LARGE';
  readonly details: CapacityDetails;
}

/** Numbers describe the failed reservation, not the host's available RAM. */
export interface CapacityDetails {
  readonly function: string;
  readonly phase: string;
  readonly requestedBytes: number;
  /** Unknown: the wasm memory buffer is a committed high-water mark, not live usage. */
  readonly inUseBytes: null;
  readonly committedBytes: number;
  readonly limitBytes: number;
  /** Rust wasm32 Vec also requires each allocation to fit isize::MAX. */
  readonly allocationLimitBytes: number;
  /** Element counts of the arrays passed to the binding. */
  readonly input: Readonly<Record<string, number | readonly number[]>>;
  /** Scalar binding parameters, including the dimension and thresholds. */
  readonly parameters: Readonly<Record<string, unknown>>;
  readonly elements?: number;
  readonly elementBytes?: number;
  readonly capacityEstimate?: {
    /** Absolute element ceiling of this buffer alone, excluding every other allocation. */
    readonly maximumElements?: number;
    /** Fresh-instance buffer model for equal support lengths, when available. */
    readonly maximumEqualSamples?: number;
    readonly method: string;
  };
}
