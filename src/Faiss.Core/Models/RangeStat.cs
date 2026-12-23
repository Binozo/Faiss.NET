namespace Faiss.Models;

public enum RangeStat
{
    /// <summary>[min - rs*(max-min), max + rs*(max-min)]</summary>
    RS_minmax = 0,

    /// <summary>[mean - std * rs, mean + std * rs]</summary>
    RS_meanstd = 1,

    /// <summary>[Q(rs), Q(1-rs)]</summary>
    RS_quantiles = 2,

    /// <summary>Alternate optimization of reconstruction error</summary>
    RS_optim = 3
}
