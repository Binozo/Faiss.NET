using Faiss.VectorData.Tests.Conformance.Support;
using VectorData.ConformanceTests;

namespace Faiss.VectorData.Tests.Conformance;

public class FaissCollectionManagementTests(FaissFixture fixture) : CollectionManagementTests<string>(fixture), IClassFixture<FaissFixture>;
