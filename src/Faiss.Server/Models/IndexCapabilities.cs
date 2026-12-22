namespace Faiss.Server.Models;

[Flags]
public enum IndexCapabilities
{
    None         = 0,
    Search       = 1 << 0,
    Assign       = 1 << 1,
    SearchParams = 1 << 2,
    RangeSearch  = 1 << 3,
    Reconstruct  = 1 << 4,
    Add          = 1 << 5,
    AddWithIds   = 1 << 6,
    Train        = 1 << 7,
    RemoveIds    = 1 << 8,
}