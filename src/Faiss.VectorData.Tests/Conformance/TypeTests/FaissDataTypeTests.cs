using Faiss.VectorData.Tests.Conformance.Support;
using VectorData.ConformanceTests.Support;
using VectorData.ConformanceTests.TypeTests;

namespace Faiss.VectorData.Tests.Conformance.TypeTests;

public class FaissDataTypeTests(FaissDataTypeTests.Fixture fixture) : DataTypeTests<string, DataTypeTests<string>.DefaultRecord>(fixture), IClassFixture<FaissDataTypeTests.Fixture>
{
    public new class Fixture : DataTypeTests<string, DefaultRecord>.Fixture
    {
        public override TestStore TestStore => FaissTestStore.Instance;
    }
}
