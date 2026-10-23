// What Vite's client types declare for `?url` imports (vite/client is not
// installed in the consumer project).
declare module "*?url" {
  const url: string;
  export default url;
}
